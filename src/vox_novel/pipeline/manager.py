from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple
from vox_novel.models.domain import Chapter, Novel
from vox_novel.models.series_knowledge import SeriesKnowledge
from vox_novel.scrapers.registry import registry as default_scraper_registry
from vox_novel.storage.file import StorageManager
from vox_novel.storage.knowledge import KnowledgeManager
from vox_novel.translators import backend
from vox_novel.translators.chat import ChatTranslator
from vox_novel.translators.registry import translator_registry
from vox_novel.tts.registry import tts_registry


class NovelPipeline:
    """Orchestrates scraping, entity discovery/review, translating, knowledge retention, and storage."""

    def __init__(
        self,
        scraper_registry=None,
        storage_manager: Optional[StorageManager] = None,
        knowledge_manager: Optional[KnowledgeManager] = None,
    ):
        self.scraper_registry = scraper_registry or default_scraper_registry
        self.storage = storage_manager or StorageManager()
        self.knowledge = knowledge_manager or KnowledgeManager()

    async def scrape_novel(self, url: str) -> Novel:
        scraper = self.scraper_registry.get_scraper_for_url(url)
        novel = await scraper.get_novel_info(url)
        self.storage.save_novel_metadata(novel)
        return novel

    async def get_chapter_raw(self, url: str) -> Chapter:
        scraper = self.scraper_registry.get_scraper_for_url(url)
        return await scraper.get_chapter(url)

    async def pre_scan_chapter_entities(
        self,
        chapter: Chapter,
        target_lang: str = "th",
        translator_name: str = "openrouter",
        model: Optional[str] = None,
        progress_callback: Optional[callable] = None,
    ) -> Tuple[List[dict], List[dict], SeriesKnowledge]:
        """Detect newly introduced terms and characters for user review before translating."""
        series_knowledge = self.knowledge.load_or_init(
            series_id=chapter.book_id, target_lang=target_lang
        )

        if chapter.source_language == target_lang:
            return [], [], series_knowledge

        chosen_model = model or backend.draft_model(
            translator_name if translator_name in backend.ENV_PREFIX else "openrouter"
        )
        translator = translator_registry.get_translator(translator_name, model=chosen_model)
        if isinstance(translator, ChatTranslator):
            new_terms, new_chars = await translator.detect_new_entities_for_review(
                chapter_text=chapter.full_text,
                existing_knowledge=series_knowledge,
                target_lang=target_lang,
                status_callback=progress_callback,
            )
            return new_terms, new_chars, series_knowledge

        return [], [], series_knowledge

    async def scrape_and_translate_chapter(
        self,
        url: str,
        target_lang: Optional[str] = "th",
        translator_name: str = "openrouter",
        translator_kwargs: Optional[dict] = None,
        auto_learn: bool = True,
        chapter_obj: Optional[Chapter] = None,
        progress_callback: Optional[callable] = None,
        agentic_mode: bool = True,
    ) -> Chapter:
        chapter = chapter_obj or await self.get_chapter_raw(url)

        # If chapter source language already matches target language (e.g. Readtoon is already Thai):
        if target_lang and chapter.source_language == target_lang:
            chapter.target_language = target_lang
            if not chapter.translated_title:
                chapter.translated_title = chapter.title
            for p in chapter.paragraphs:
                if not p.translated_text:
                    p.translated_text = p.text
            if progress_callback:
                import inspect
                cb_res = progress_callback(100, "Content already in Thai. Ingested directly!")
                if inspect.isawaitable(cb_res):
                    await cb_res
            # A re-fetch must not throw away speaker labels made since.
            chapter.inherit_attribution(self.storage.get_chapter(chapter.book_id, chapter.id))
            self.storage.save_chapter(chapter)
            return chapter

        if target_lang:
            kwargs = translator_kwargs or {}

            translator = translator_registry.get_translator(translator_name, **kwargs)

            series_knowledge = self.knowledge.load_or_init(
                series_id=chapter.book_id, target_lang=target_lang
            )

            if isinstance(translator, ChatTranslator):
                chapter.translated_title = await translator.translate_text(
                    chapter.title,
                    target_lang=target_lang,
                    knowledge=series_knowledge,
                )
                chapter.paragraphs = await translator.translate_paragraphs(
                    chapter.paragraphs,
                    target_lang=target_lang,
                    knowledge=series_knowledge,
                    progress_callback=progress_callback,
                )
                chapter.target_language = target_lang

                # Agentic Critic/Editor Step: Polishes draft for natural Thai flow & strict glossary alignment
                if agentic_mode:
                    # The editor pass sees both the draft and the English original, so
                    # it can repair meaning as well as phrasing -- it is where a
                    # stronger model earns its cost. It also batches 25 paragraphs to
                    # the draft's 15, so running the better model only here is cheaper
                    # than running it only on the draft.
                    polish_translator = self._polish_translator(translator, translator_name, kwargs)
                    chapter.paragraphs = await polish_translator.polish_paragraphs_agent(
                        chapter.paragraphs,
                        target_lang=target_lang,
                        knowledge=series_knowledge,
                        progress_callback=progress_callback,
                    )

                if auto_learn:
                    sample_orig = chapter.full_text[:4000]
                    sample_trans = chapter.translated_full_text[:4000]
                    updated_knowledge = await translator.extract_novel_knowledge(
                        sample_orig, sample_trans, series_knowledge
                    )
                    self.knowledge.save(updated_knowledge)
            else:
                chapter = await translator.translate_chapter(chapter, target_lang=target_lang)

        # Keeps labels only where the translation came out identical; a changed
        # paragraph keeps nothing, since a label was made on the old wording.
        chapter.inherit_attribution(self.storage.get_chapter(chapter.book_id, chapter.id))
        self.storage.save_chapter(chapter)
        return chapter

    async def synthesize_chapter_audio(
        self,
        series_id: str,
        chapter_id: str,
        engine_name: str = "voxcpm2",
        voice_description: Optional[str] = None,
        reference_audio: Optional[Path] = None,
        progress_callback: Optional[Callable[[int, str], Any]] = None,
        engine_kwargs: Optional[dict] = None,
    ) -> Path:
        """Synthesize chapter text into master audio using the selected TTS engine."""
        chapter = self.storage.get_chapter(series_id, chapter_id)
        if not chapter:
            raise ValueError(f"Chapter '{chapter_id}' not found in series '{series_id}'")

        knowledge = self.knowledge.load_or_init(
            series_id, target_lang=chapter.target_language or "th"
        )
        ref_audio = reference_audio or (
            Path(knowledge.narrator_voice_ref_audio)
            if knowledge.narrator_voice_ref_audio and Path(knowledge.narrator_voice_ref_audio).exists()
            else None
        )

        kwargs = engine_kwargs or {}
        tts_engine = tts_registry.get_tts(engine_name, **kwargs)

        output_dir = self.storage.base_dir / series_id / "chapters"
        audio_path = await tts_engine.synthesize_chapter(
            chapter=chapter,
            output_dir=output_dir,
            use_translated=True,
            # Pass the per-chapter override as-is. synthesize_chapter falls back to
            # knowledge on its own; collapsing the two here would make every call
            # indistinguishable from an override and defeat the prompt cache.
            voice_description=voice_description,
            reference_audio=ref_audio,
            knowledge=knowledge,
            progress_callback=progress_callback,
            translator=self.voice_prompt_translator(),
        )

        # synthesize_chapter caches the control prompts it derived; persist only
        # those fields. A full save would overwrite any glossary or voice edit made
        # while this multi-minute job was running.
        self._persist_derived_control_prompts(
            series_id, knowledge, overridden=bool(voice_description)
        )
        chapter.audio_path = str(audio_path)
        self.storage.save_chapter(chapter)
        return audio_path

    async def detect_speakers(
        self,
        series_id: str,
        chapter_id: str,
        extract_registry_first: bool = False,
        use_translated: bool = True,
        confirm_model: Optional[str] = None,
        progress_callback: Optional[Callable[[int, str], Any]] = None,
    ) -> dict:
        """Attribute every paragraph of a chapter to a speaker.

        Runs after translation and before synthesis, and is re-runnable without
        re-translating -- which matters because attribution accuracy depends on a
        registry the user is expected to curate between runs.
        """
        from vox_novel.speaker.detector import (
            annotate_chapter,
            extract_registry,
            score_attribution,
        )

        chapter = self.storage.get_chapter(series_id, chapter_id)
        if not chapter:
            raise ValueError(f"Chapter '{chapter_id}' not found in series '{series_id}'")

        translator = self.speaker_translator()
        if translator is None:
            raise RuntimeError(
                "Speaker detection needs an LLM. Set OPENROUTER_API_KEY, "
                "OPENROUTER_BASE_URL to point at a local server, or "
                "LLM_BACKEND=codex to use your Codex CLI login."
            )

        target_lang = chapter.target_language or "th"
        knowledge = self.knowledge.load_or_init(series_id, target_lang=target_lang)
        # What the run started from, so only its own changes are written back.
        before = knowledge.model_copy(deep=True)

        added = []
        if extract_registry_first or not knowledge.characters:
            if progress_callback:
                await self._report(progress_callback, 5, "Building the character registry...")
            added = await extract_registry(
                chapter, knowledge, translator, use_translated=use_translated
            )

        # A second model turns an uncertain attribution into narration rather than
        # a wrong voice, which is the difference between a feature that degrades
        # and one that actively sounds broken.
        confirm_with = self.speaker_translator(model=confirm_model) if confirm_model else None

        result = await annotate_chapter(
            chapter, knowledge, translator,
            use_translated=use_translated,
            progress_callback=progress_callback,
            confirm_with=confirm_with,
        )

        # The run takes minutes. Saving the objects it loaded would overwrite
        # whatever was edited meanwhile -- corrections on the review page, which
        # are the gold labels, or occupancy edited in the glossary. Apply this
        # run's changes onto what is stored now instead.
        knowledge = self._merge_detected_knowledge(series_id, target_lang, before, knowledge)
        chapter = self._merge_detected_chapter(series_id, chapter)

        result["registry_added"] = added
        result["near_duplicates"] = knowledge.near_duplicate_characters()
        # Verified lines survive a re-run, so scoring against them measures this
        # run rather than the one that produced the labels.
        result["score"] = score_attribution(chapter)
        return result

    # Character fields speaker detection writes. Everything else on a profile --
    # voices, aliases, occupancy -- belongs to the human.
    _DETECTED_CHARACTER_FIELDS = ("is_narrator", "speech_style", "line_count", "last_seen_chapter")

    def _merge_detected_knowledge(self, series_id, target_lang, before, after):
        """Write only what this run changed onto the registry as stored now."""
        fresh = self.knowledge.load_or_init(series_id, target_lang=target_lang)
        for key, char in after.characters.items():
            stored = fresh.characters.get(key)
            if stored is None:
                # New this run: add it. Absent from the snapshot too means a
                # human deleted it meanwhile, and that deletion stands.
                if key not in before.characters:
                    fresh.characters[key] = char
                continue
            old = before.characters.get(key)
            for field in self._DETECTED_CHARACTER_FIELDS:
                value = getattr(char, field)
                if old is None or getattr(old, field) != value:
                    setattr(stored, field, value)
        if after.narration_note != before.narration_note:
            fresh.narration_note = after.narration_note
        self.knowledge.save(fresh)
        return fresh

    def _merge_detected_chapter(self, series_id, worked):
        """Write this run's attribution onto the chapter as stored now.

        The model's guess is recorded on every paragraph. The working speaker is
        written only where no human has ruled -- checked against the stored
        chapter, since a verdict may have landed while the run was going.
        """
        fresh = self.storage.get_chapter(series_id, worked.id) or worked
        by_index = {p.index: p for p in worked.paragraphs}
        for paragraph in fresh.paragraphs:
            done = by_index.get(paragraph.index)
            if done is None:
                continue
            paragraph.speaker_detected = done.speaker_detected
            paragraph.speech_type_detected = done.speech_type_detected
            if not paragraph.speaker_verified:
                paragraph.speaker = done.speaker
                paragraph.speech_type = done.speech_type
        self.storage.save_chapter(fresh)
        return fresh

    @staticmethod
    async def _report(progress_callback, pct: int, msg: str) -> None:
        import inspect

        result = progress_callback(pct, msg)
        if inspect.isawaitable(result):
            await result

    @staticmethod
    def speaker_translator(model: Optional[str] = None):
        """The translator used for speaker attribution.

        A local server needs no API key, so the presence of a base URL is enough
        on its own; returns None when neither is configured. A CLI backend brings
        its own login.
        """
        import os

        name = backend.active_backend()
        if (
            name == "openrouter"
            and not os.getenv("OPENROUTER_API_KEY")
            and not os.getenv("OPENROUTER_BASE_URL")
        ):
            return None
        model = model or backend.speaker_model(name)
        try:
            return translator_registry.get_translator(name, model=model)
        except Exception:
            return None

    def _persist_derived_control_prompts(self, series_id: str, knowledge, overridden: bool) -> None:
        """Backfill control prompts for a series no endpoint has derived one for.

        The Voice Studio endpoints derive at save time, so synthesis only needs to
        fill a gap -- never to overwrite. A prompt is written back only into an
        empty field AND only when the description it was derived from still matches
        what is stored, so an edit made during this multi-minute job is left alone
        while an unrelated write elsewhere in the glossary does not suppress the
        backfill. A per-chapter override writes nothing at all.
        """
        if overridden:
            return
        fresh = self.knowledge.load_or_init(series_id, target_lang=knowledge.target_language)

        def _same_description(stored: Optional[str], used: Optional[str]) -> bool:
            # A description change clears the cached prompt rather than replacing
            # it, so an empty field can mean either "never derived" or "just
            # edited". Comparing the description this job derived from tells them
            # apart -- and unlike a whole-file timestamp, an unrelated glossary
            # write during the job does not suppress the backfill.
            return (stored or "").strip() == (used or "").strip()

        dirty = False
        if (
            knowledge.narrator_voice_control_prompt
            and not fresh.narrator_voice_control_prompt
            and _same_description(
                fresh.narrator_voice_description, knowledge.narrator_voice_description
            )
        ):
            fresh.narrator_voice_control_prompt = knowledge.narrator_voice_control_prompt
            dirty = True
        for char in knowledge.characters.values():
            target = fresh.find_character(char.name_en)
            if (
                target is not None
                and char.voice_control_prompt
                and not target.voice_control_prompt
                and _same_description(target.voice_description, char.voice_description)
            ):
                target.voice_control_prompt = char.voice_control_prompt
                dirty = True
        if dirty:
            self.knowledge.save(fresh)

    @staticmethod
    def _polish_translator(draft_translator, translator_name: str, kwargs: dict):
        """Return the translator to use for the editor pass.

        OPENROUTER_POLISH_MODEL (CODEX_CLI_POLISH_MODEL for Codex) lets the editor
        pass run on a different (usually stronger) model than the draft. Unset, the
        draft translator is reused, so behaviour is unchanged.
        """
        polish_model = backend.polish_model(translator_name)
        if not polish_model or polish_model == getattr(draft_translator, "model_name", None):
            return draft_translator
        try:
            return translator_registry.get_translator(
                translator_name, **{**kwargs, "model": polish_model}
            )
        except Exception:
            return draft_translator

    @staticmethod
    def voice_prompt_translator():
        """The translator used to turn voice descriptions into English control prompts.

        Returns None when no LLM is configured, which leaves voice design on the
        offline keyword table.
        """
        import os

        name = backend.active_backend()
        if name == "openrouter" and not os.getenv("OPENROUTER_API_KEY"):
            return None
        try:
            return translator_registry.get_translator(name, model=backend.draft_model(name))
        except Exception:
            return None

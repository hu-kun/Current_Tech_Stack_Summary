"""FastAPI portal: dashboard, trends, job search, learning priorities, ask.

Pages render server-side with Jinja2. Numeric results come from the same
skill report and question tools as the CLI; search uses hybrid retrieval
(keyword works before embeddings are indexed). Visitor skill lists are used
for the current request only and are never saved. A local profile file may be
read to prefill the learning form.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, select, text

from .config import get_database_url, load_config
from .db import create_db_engine, create_session_factory
from .extraction import DEFAULT_API_KEY_ENV, DEFAULT_MODEL, EXTRACTION_VERSION
from .learning import (
    build_learning_report,
    load_profile,
    parse_skills_text,
)
from .models import CollectionRun, JobPosting
from .questions import (
    DeepSeekAnswerClient,
    QuestionError,
    QuestionOptions,
    answer_question,
)
from .report import ReportFilters, iso_utc
from .retrieval import SEARCH_MODES, SearchOptions, render_search_text, search_postings
from .skills import SkillReportOptions, build_skill_report

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
templates.env.filters["pct"] = lambda value: f"{float(value or 0) * 100:.1f}%"
templates.env.filters["date10"] = lambda value: (value or "")[:10]

PORTAL_NOTES = [
    "Counts describe the postings collected by this service, not every job in the market.",
    "Trend periods use the first date this service observed a posting; collection "
    "history begins when the service started observing boards.",
    "A skill missing from a profile or a posting means it was not reported; it does "
    "not mean the person lacks it or the posting does not mention it.",
    "Excerpts come from public job descriptions; review source terms before publishing.",
]


def _filters_from_params(
    config: Any,
    location: str | None,
    role_regex: str | None,
    company: str | None,
    include_inactive: bool,
) -> tuple[ReportFilters, dict[str, Any]]:
    location_value = (
        config.report_defaults.location if location is None else location
    )
    role_value = (
        config.report_defaults.role_title_regex if role_regex is None else role_regex
    )
    location_clean = (location_value or "").strip() or None
    role_clean = (role_value or "").strip() or None
    company_clean = (company or "").strip() or None
    filters = ReportFilters(
        location=location_clean,
        role_title_regex=role_clean,
        include_inactive=include_inactive,
        companies=(company_clean,) if company_clean else (),
    )
    filter_form = {
        "location": location_clean or "",
        "role_regex": role_clean or "",
        "company": company_clean or "",
        "include_inactive": include_inactive,
    }
    return filters, filter_form


def _years_value(raw: str | None) -> float | None:
    if raw is None or not str(raw).strip():
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError("years must be a number") from exc
    if value < 0:
        raise ValueError("years cannot be negative")
    return value


def _latest_run(session: Any) -> dict[str, Any] | None:
    run = session.scalars(
        select(CollectionRun).order_by(CollectionRun.id.desc()).limit(1)
    ).first()
    if run is None:
        return None
    return {
        "id": run.id,
        "status": run.status,
        "started_at": iso_utc(run.started_at),
        "finished_at": iso_utc(run.finished_at),
        "boards_succeeded": run.boards_succeeded,
        "boards_configured": run.boards_configured,
        "postings_fetched": run.postings_fetched,
        "error_summary": run.error_summary,
    }


class _LazyConfig:
    """Load the boards config on first use so importing the module is safe.

    ``techstack serve --config <path>`` can then be started from any working
    directory: uvicorn imports this module before the explicit app is built,
    and the module-level default app must not fail if the default config path
    is absent.
    """

    def __init__(self, path: str | None) -> None:
        self._path = path
        self._loaded: Any = None

    def get(self) -> Any:
        if self._loaded is None:
            self._loaded = load_config(self._path)
        return self._loaded

    @property
    def boards(self) -> Any:
        return self.get().boards

    @property
    def report_defaults(self) -> Any:
        return self.get().report_defaults

    @property
    def source(self) -> str:
        return self.get().source


def create_app(
    *,
    database_url: str | None = None,
    config_path: str | None = None,
    embedder: Any = None,
) -> FastAPI:
    config = _LazyConfig(config_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = create_db_engine(get_database_url(database_url))
        app.state.engine = engine
        app.state.session_factory = create_session_factory(engine)
        app.state.config = config.get()
        app.state.embedder = embedder
        try:
            yield
        finally:
            engine.dispose()

    app = FastAPI(title="Current Tech Stack Summary", lifespan=lifespan)
    app.state.config = config

    def page_context(request: Request, filters: ReportFilters, filter_form: dict[str, Any], **extra: Any) -> dict[str, Any]:
        return {
            "request": request,
            "config": config,
            "filters": filters,
            "filter_form": filter_form,
            "notes": PORTAL_NOTES,
            **extra,
        }

    def session_scope():
        return request_session_scope(app)

    @app.get("/", response_class=HTMLResponse)
    def index(
        request: Request,
        location: str | None = None,
        role_regex: str | None = None,
        company: str | None = None,
        include_inactive: bool = False,
    ):
        filters, filter_form = _filters_from_params(
            config, location, role_regex, company, include_inactive
        )
        try:
            with session_scope() as session:
                report = build_skill_report(
                    session,
                    configured_boards=config.boards,
                    options=SkillReportOptions(filters=filters, top_n=15),
                )
                latest_run = _latest_run(session)
                total_active = int(
                    session.scalar(
                        select(func.count(JobPosting.id)).where(
                            JobPosting.is_active.is_(True)
                        )
                    )
                    or 0
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return templates.TemplateResponse(
            request,
            "index.html",
            page_context(
                request,
                filters,
                filter_form,
                active_nav="overview",
                report=report,
                latest_run=latest_run,
                total_active=total_active,
            ),
        )

    @app.get("/trends", response_class=HTMLResponse)
    def trends(
        request: Request,
        location: str | None = None,
        role_regex: str | None = None,
        company: str | None = None,
        include_inactive: bool = False,
        period: str = "month",
        top: int = 15,
    ):
        filters, filter_form = _filters_from_params(
            config, location, role_regex, company, include_inactive
        )
        try:
            with session_scope() as session:
                report = build_skill_report(
                    session,
                    configured_boards=config.boards,
                    options=SkillReportOptions(
                        filters=filters, top_n=top, period=period
                    ),
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return templates.TemplateResponse(
            request,
            "trends.html",
            page_context(
                request,
                filters,
                filter_form,
                active_nav="trends",
                report=report,
                period=period,
                top=top,
            ),
        )

    @app.get("/jobs", response_class=HTMLResponse)
    def jobs(
        request: Request,
        q: str = "",
        mode: str = "hybrid",
        limit: int = 10,
        location: str | None = None,
        role_regex: str | None = None,
        company: str | None = None,
        include_inactive: bool = False,
    ):
        filters, filter_form = _filters_from_params(
            config, location, role_regex, company, include_inactive
        )
        query = (q or "").strip()
        search_result: dict[str, Any] | None = None
        recent: list[dict[str, Any]] = []
        error: str | None = None
        if query:
            try:
                with session_scope() as session:
                    search_result = search_postings(
                        session,
                        query,
                        options=SearchOptions(
                            filters=filters, mode=mode, limit=limit
                        ),
                        embedder=app.state.embedder,
                    )
            except ValueError as exc:
                error = str(exc)
        else:
            with session_scope() as session:
                rows = session.scalars(
                    select(JobPosting)
                    .where(
                        *_simple_scope(filters),
                    )
                    .order_by(JobPosting.first_observed_at.desc(), JobPosting.id.desc())
                    .limit(min(limit, 25))
                ).all()
                recent = [
                    {
                        "posting_id": posting.id,
                        "company": posting.company,
                        "title": posting.title,
                        "location": posting.location,
                        "url": posting.url,
                        "first_observed_at": iso_utc(posting.first_observed_at),
                        "is_active": posting.is_active,
                    }
                    for posting in rows
                ]
        return templates.TemplateResponse(
            request,
            "jobs.html",
            page_context(
                request,
                filters,
                filter_form,
                active_nav="jobs",
                q=query,
                mode=mode,
                limit=limit,
                modes=list(SEARCH_MODES),
                search_result=search_result,
                search_text=(
                    render_search_text(search_result) if search_result else ""
                ),
                recent=recent,
                error=error,
            ),
        )

    @app.get("/learning", response_class=HTMLResponse)
    def learning(
        request: Request,
        skills: str | None = None,
        role: str | None = None,
        years: str | None = None,
        run: bool = False,
        top: int = 10,
        location: str | None = None,
        role_regex: str | None = None,
        company: str | None = None,
        include_inactive: bool = False,
    ):
        filters, filter_form = _filters_from_params(
            config, location, role_regex, company, include_inactive
        )
        profile = load_profile()
        skills_value = skills if skills is not None else ", ".join(profile.skills)
        role_value = (
            role
            if role is not None
            else (profile.target_role or "")
        )
        years_value = (
            years
            if years is not None
            else (
                f"{profile.years_experience:g}"
                if profile.years_experience is not None
                else ""
            )
        )
        report: dict[str, Any] | None = None
        error: str | None = None
        if run:
            try:
                user_skills = parse_skills_text(skills_value)
                target_role = (role_value or "").strip() or None
                with session_scope() as session:
                    report = build_learning_report(
                        session,
                        configured_boards=config.boards,
                        filters=filters,
                        user_skills=user_skills,
                        target_role=target_role,
                        years_experience=_years_value(years_value),
                        top_n=top,
                    )
            except ValueError as exc:
                error = str(exc)
        return templates.TemplateResponse(
            request,
            "learning.html",
            page_context(
                request,
                filters,
                filter_form,
                active_nav="learning",
                skills_value=skills_value,
                role_value=role_value,
                years_value=years_value,
                report=report,
                error=error,
                profile_present=bool(profile.skills or profile.target_role or profile.years_experience is not None),
                top=top,
            ),
        )

    @app.get("/ask", response_class=HTMLResponse)
    def ask(
        request: Request,
        q: str = "",
        llm: bool = False,
        limit: int = 5,
        location: str | None = None,
        role_regex: str | None = None,
        company: str | None = None,
        include_inactive: bool = False,
    ):
        filters, filter_form = _filters_from_params(
            config, location, role_regex, company, include_inactive
        )
        question = (q or "").strip()
        result: dict[str, Any] | None = None
        error: str | None = None
        llm_note: str | None = None
        if question:
            synthesizer = None
            if llm:
                if os.environ.get(DEFAULT_API_KEY_ENV):
                    try:
                        synthesizer = DeepSeekAnswerClient(model=DEFAULT_MODEL)
                    except QuestionError as exc:
                        llm_note = str(exc)
                else:
                    llm_note = (
                        f"{DEFAULT_API_KEY_ENV} is not configured; showing the "
                        "evidence-based answer without an LLM summary."
                    )
            try:
                with session_scope() as session:
                    result = answer_question(
                        session,
                        question,
                        configured_boards=config.boards,
                        options=QuestionOptions(
                            filters=filters,
                            search_limit=limit,
                        ),
                        embedder=app.state.embedder,
                        synthesizer=synthesizer,
                    )
            except (ValueError, QuestionError) as exc:
                error = str(exc)
            finally:
                if synthesizer is not None:
                    synthesizer.close()
        return templates.TemplateResponse(
            request,
            "ask.html",
            page_context(
                request,
                filters,
                filter_form,
                active_nav="ask",
                q=question,
                llm=llm,
                limit=limit,
                result=result,
                error=error,
                llm_note=llm_note,
            ),
        )

    @app.get("/sample", response_class=HTMLResponse)
    def sample(
        request: Request,
        location: str | None = None,
        role_regex: str | None = None,
        company: str | None = None,
        include_inactive: bool = False,
    ):
        filters, filter_form = _filters_from_params(
            config, location, role_regex, company, include_inactive
        )
        with session_scope() as session:
            report = build_skill_report(
                session,
                configured_boards=config.boards,
                options=SkillReportOptions(filters=filters, top_n=10),
            )
            learning_report = build_learning_report(
                session,
                configured_boards=config.boards,
                filters=filters,
                user_skills=("Python", "SQL"),
                target_role=None,
                years_experience=2,
                top_n=5,
            )
        return templates.TemplateResponse(
            request,
            "sample.html",
            page_context(
                request,
                filters,
                filter_form,
                active_nav="sample",
                report=report,
                learning_report=learning_report,
            ),
        )

    @app.get("/api/skills")
    def api_skills(
        location: str | None = None,
        role_regex: str | None = None,
        company: str | None = None,
        include_inactive: bool = False,
        period: str = "month",
        top: int = 20,
    ):
        filters, _ = _filters_from_params(
            config, location, role_regex, company, include_inactive
        )
        try:
            with session_scope() as session:
                report = build_skill_report(
                    session,
                    configured_boards=config.boards,
                    options=SkillReportOptions(
                        filters=filters, top_n=top, period=period
                    ),
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(report)

    @app.get("/api/search")
    def api_search(
        q: str,
        mode: str = "hybrid",
        limit: int = 10,
        location: str | None = None,
        role_regex: str | None = None,
        company: str | None = None,
        include_inactive: bool = False,
    ):
        filters, _ = _filters_from_params(
            config, location, role_regex, company, include_inactive
        )
        try:
            with session_scope() as session:
                result = search_postings(
                    session,
                    q,
                    options=SearchOptions(filters=filters, mode=mode, limit=limit),
                    embedder=app.state.embedder,
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(result)

    @app.get("/api/learning")
    def api_learning(
        skills: str = "",
        role: str = "",
        years: str | None = None,
        top: int = 10,
        location: str | None = None,
        role_regex: str | None = None,
        company: str | None = None,
        include_inactive: bool = False,
    ):
        filters, _ = _filters_from_params(
            config, location, role_regex, company, include_inactive
        )
        try:
            with session_scope() as session:
                report = build_learning_report(
                    session,
                    configured_boards=config.boards,
                    filters=filters,
                    user_skills=parse_skills_text(skills),
                    target_role=(role or "").strip() or None,
                    years_experience=_years_value(years),
                    top_n=top,
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(report)

    @app.get("/api/ask")
    def api_ask(
        q: str,
        limit: int = 5,
        location: str | None = None,
        role_regex: str | None = None,
        company: str | None = None,
        include_inactive: bool = False,
    ):
        filters, _ = _filters_from_params(
            config, location, role_regex, company, include_inactive
        )
        try:
            with session_scope() as session:
                result = answer_question(
                    session,
                    q,
                    configured_boards=config.boards,
                    options=QuestionOptions(filters=filters, search_limit=limit),
                    embedder=app.state.embedder,
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(result)

    @app.get("/healthz")
    def healthz():
        try:
            with session_scope() as session:
                session.execute(text("SELECT 1"))
        except Exception as exc:  # pragma: no cover - depends on database state
            return JSONResponse(
                {"status": "error", "detail": exc.__class__.__name__}, status_code=503
            )
        return {"status": "ok"}

    return app


def request_session_scope(app: FastAPI):
    return app.state.session_factory()


def _simple_scope(filters: ReportFilters) -> list[Any]:
    conditions: list[Any] = []
    if filters.location:
        escaped = (
            filters.location.replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        conditions.append(
            JobPosting.location.ilike(f"%{escaped}%", escape="\\")
        )
    if filters.role_title_regex:
        conditions.append(JobPosting.title.op("~*")(filters.role_title_regex))
    if filters.companies:
        conditions.append(JobPosting.company.in_(list(filters.companies)))
    if not filters.include_inactive:
        conditions.append(JobPosting.is_active.is_(True))
    return conditions


app = create_app()


__all__ = ["app", "create_app"]

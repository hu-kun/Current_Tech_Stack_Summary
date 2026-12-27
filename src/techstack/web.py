"""FastAPI portal: dashboard, trends, job search, learning priorities, ask.

Pages render server-side with Jinja2. Numeric results come from the same
skill report and question tools as the CLI; search uses hybrid retrieval
(keyword works before embeddings are indexed). Visitor skill lists are used
for the current request only and are never saved. A local profile file may be
read to prefill the learning form.
"""

from __future__ import annotations

import os
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import parse_qsl

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, ConfigDict
from sqlalchemy import func, select, text

from .compare_data import (
    SAMPLE_SNAPSHOT_ID,
    sample_coverage,
    sample_dataset,
    sample_posting_detail,
)
from .provenance import (
    APPROVED_PUBLIC_FIXTURE_IDS,
    DEMO_FIXTURE_ID,
    SAMPLE_NOTICE,
    SYNTHETIC_DEMO_PROVENANCE,
    SYNTHETIC_NOTICE,
    classify_posting_provenance,
    is_approved_public_snapshot,
)
from .comparison import (
    build_weekend_exercise,
    compare_jobs,
    normalize_trial_skills,
    rank_skill_pairs,
)
from .config import get_database_url, load_config
from . import public_positions
from .db import create_db_engine, create_session_factory
from .snapshots import (
    SnapshotError,
    compute_snapshot_changes,
    latest_published_snapshot_id,
    load_comparison_dataset,
    load_snapshot_posting_detail,
    load_visible_snapshot,
)
from .extraction import (
    DEFAULT_API_KEY_ENV,
    DEFAULT_MODEL,
    EXTRACTION_VERSION,
    normalize_skill,
)
from .learning import (
    LearningProfile,
    build_learning_report,
    load_profile,
    parse_skills_text,
)
from .models import AnalysisSnapshot, CollectionRun, JobPosting
from .questions import (
    DeepSeekAnswerClient,
    QuestionError,
    QuestionOptions,
    answer_question,
)
from .replay import (
    DEFAULT_FIXTURE_PATH as DEFAULT_REPLAY_FIXTURE_PATH,
    ReplayError,
    build_replay_report,
    load_replay_fixture,
)
from .report import ReportFilters, iso_utc
from .retrieval import SEARCH_MODES, SearchOptions, render_search_text, search_postings
from .skills import SkillReportOptions, build_skill_report

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
templates.env.filters["pct"] = lambda value: f"{float(value or 0) * 100:.1f}%"
templates.env.filters["date10"] = lambda value: (value or "")[:10]

NO_STORE_HEADERS = {
    "Cache-Control": "no-store, max-age=0",
    "Pragma": "no-cache",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}


def _no_store(response):
    for key, value in NO_STORE_HEADERS.items():
        response.headers[key] = value
    return response


def _request_public_demo(public_demo: bool | None) -> bool:
    if public_demo is not None:
        return bool(public_demo)
    return os.environ.get("TECHSTACK_PUBLIC_DEMO", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _strip_private_review_content(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _strip_private_review_content(item)
            for key, item in value.items()
            if key not in ("review_state", "claim_id")
        }
    if isinstance(value, list):
        return [_strip_private_review_content(item) for item in value]
    return value


def _synthetic_database_info(session: Any) -> dict[str, Any]:
    postings = list(session.scalars(select(JobPosting)).all())
    snapshots = list(session.scalars(select(AnalysisSnapshot)).all())
    if not postings and not snapshots:
        return {
            "synthetic": False,
            "provenance_code": None,
            "fixture_id": None,
            "synthetic_notice": "",
            "public_demo": False,
        }
    postings_synthetic = all(
        classify_posting_provenance(posting.board_token, posting.url)
        == "synthetic"
        for posting in postings
    )
    snapshots_synthetic = all(
        snapshot.provenance == SYNTHETIC_DEMO_PROVENANCE
        and snapshot.fixture_id in APPROVED_PUBLIC_FIXTURE_IDS
        for snapshot in snapshots
    )
    if postings_synthetic and snapshots_synthetic:
        fixture_ids = {
            snapshot.fixture_id
            for snapshot in snapshots
            if snapshot.fixture_id in APPROVED_PUBLIC_FIXTURE_IDS
        }
        fixture_id = (
            DEMO_FIXTURE_ID
            if DEMO_FIXTURE_ID in fixture_ids
            else next(iter(fixture_ids), DEMO_FIXTURE_ID)
        )
        return {
            "synthetic": True,
            "provenance_code": SYNTHETIC_DEMO_PROVENANCE,
            "fixture_id": fixture_id,
            "synthetic_notice": SYNTHETIC_NOTICE,
            "public_demo": False,
        }
    return {
        "synthetic": False,
        "provenance_code": None,
        "fixture_id": None,
        "synthetic_notice": "",
        "public_demo": False,
    }


def _with_synthetic_metadata(result: Any, info: dict[str, Any]) -> Any:
    if not isinstance(result, dict):
        return result
    annotated = dict(result)
    synthetic = bool(info.get("synthetic"))
    annotated["synthetic"] = synthetic
    annotated["provenance_code"] = (
        info.get("provenance_code")
        if synthetic
        else "collected"
    )
    annotated["fixture_id"] = info.get("fixture_id") if synthetic else None
    if synthetic:
        annotated["synthetic_notice"] = (
            info.get("synthetic_notice") or SYNTHETIC_NOTICE
        )
    return annotated


def _assert_public_demo_database(session: Any) -> None:
    postings = list(session.scalars(select(JobPosting)).all())
    for posting in postings:
        if (
            classify_posting_provenance(posting.board_token, posting.url)
            != "synthetic"
        ):
            raise HTTPException(status_code=404, detail="not available")
    snapshots = list(session.scalars(select(AnalysisSnapshot)).all())
    for snapshot in snapshots:
        if (
            snapshot.provenance != SYNTHETIC_DEMO_PROVENANCE
            or snapshot.fixture_id not in APPROVED_PUBLIC_FIXTURE_IDS
        ):
            raise HTTPException(status_code=404, detail="not available")


PORTAL_NOTES = [
    "Counts describe the postings collected by this service, not every job in the market.",
    "Trend periods use the first date this service observed a posting; collection "
    "history begins when the service started observing boards.",
    "A skill missing from a profile or a posting means it was not reported; it does "
    "not mean the person lacks it or the posting does not mention it.",
    "Check each employer’s posting for current requirements and availability.",
]


class CompareRequest(BaseModel):
    """Request body for the pure server-side comparison API."""

    model_config = ConfigDict(extra="forbid")

    snapshot_id: Any = None
    sample: bool = False
    synthetic: bool = False
    cohorts: Any = None
    reported_profile: Any = None
    reported_skills: Any = None
    reported_keys: Any = None
    profile: Any = None
    trial_skills: Any = None
    trial_keys: Any = None
    trials: Any = None


class LearningRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    skills: Any = ""
    role: str | None = None
    years: Any = None
    top: int = 10
    location: str | None = None
    role_regex: str | None = None
    company: str | None = None
    include_inactive: bool = False


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    q: str = ""
    limit: int = 5
    location: str | None = None
    role_regex: str | None = None
    company: str | None = None
    include_inactive: bool = False


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    q: str = ""
    mode: str = "hybrid"
    limit: int = 10
    location: str | None = None
    role_regex: str | None = None
    company: str | None = None
    include_inactive: bool = False


def _display_skill_name(skill_key: str) -> str:
    display = normalize_skill(skill_key)[1]
    if display != skill_key:
        return display
    return " ".join(
        part[:1].upper() + part[1:] if part else part
        for part in skill_key.split(" ")
    )


def _first_present(payload: Any, *names: str) -> Any:
    for name in names:
        value = getattr(payload, name, None)
        if value is not None:
            return value
    return None


def _compare_cohorts(raw: Any, default: Sequence[str]) -> tuple[str, str]:
    if raw is None:
        cohorts = list(default)
    elif isinstance(raw, dict):
        cohorts = list(raw.keys())
    elif isinstance(raw, str):
        cohorts = [part.strip() for part in raw.split(",") if part.strip()]
    else:
        try:
            cohorts = [str(item).strip() for item in raw if str(item).strip()]
        except TypeError as exc:
            raise ValueError("cohorts must be a two-item list") from exc
    if len(cohorts) != 2 or cohorts[0] == cohorts[1]:
        raise ValueError("exactly two distinct cohorts are required")
    return cohorts[0], cohorts[1]


def _compare_trials_from_query(request: Request) -> object:
    values: list[str] = list(request.query_params.getlist("trial"))
    for key in ("trials", "trial_skills"):
        raw = request.query_params.get(key)
        if raw:
            values.append(raw)
    if not values:
        return ()
    return values


def _compare_page_dataset(
    app: FastAPI,
    *,
    sample_mode: bool,
    snapshot_id: str | None,
) -> dict[str, Any] | None:
    """Resolve the sample fixture or a published snapshot for the page."""
    if sample_mode or snapshot_id == SAMPLE_SNAPSHOT_ID:
        return sample_dataset()
    if snapshot_id:
        return _live_snapshot_dataset(app, snapshot_id)
    latest = _latest_live_snapshot_id(app)
    if latest is None:
        return None
    return _live_snapshot_dataset(app, latest)


def _live_snapshot_dataset(app: FastAPI, snapshot_id: str) -> dict[str, Any]:
    public_only = bool(getattr(app.state, "public_demo", False))
    with app.state.session_factory() as session:
        session.execute(text("SET TRANSACTION READ ONLY"))
        if public_only:
            _assert_public_demo_database(session)
        snapshot = load_visible_snapshot(
            session, snapshot_id, public_only=public_only
        )
        if snapshot is None:
            raise HTTPException(status_code=404, detail="snapshot not found")
        dataset = load_comparison_dataset(session, snapshot_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="snapshot not found")
    return dataset


def _latest_live_snapshot_id(app: FastAPI) -> str | None:
    public_only = bool(getattr(app.state, "public_demo", False))
    with app.state.session_factory() as session:
        session.execute(text("SET TRANSACTION READ ONLY"))
        if public_only:
            _assert_public_demo_database(session)
        snapshot_id = latest_published_snapshot_id(
            session, public_only=public_only
        )
    return str(snapshot_id) if snapshot_id is not None else None


def _snapshot_posting_detail(
    app: FastAPI, snapshot_id: str, posting_id: str
) -> dict[str, Any] | None:
    if snapshot_id == SAMPLE_SNAPSHOT_ID:
        return _strip_private_review_content(
            sample_posting_detail(posting_id)
        )
    public_only = bool(getattr(app.state, "public_demo", False))
    with app.state.session_factory() as session:
        session.execute(text("SET TRANSACTION READ ONLY"))
        if public_only:
            _assert_public_demo_database(session)
        snapshot = load_visible_snapshot(
            session, snapshot_id, public_only=public_only
        )
        if snapshot is None:
            return None
        detail = load_snapshot_posting_detail(session, snapshot_id, posting_id)
    if detail is None:
        return None
    return _strip_private_review_content(detail)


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


class _FormData:
    """Small urlencoded form container avoiding a multipart dependency."""

    def __init__(self, pairs: Sequence[tuple[str, str]]):
        self._data: dict[str, list[str]] = {}
        for key, value in pairs:
            self._data.setdefault(key, []).append(value)

    def get(self, key: str, default: Any = None) -> Any:
        values = self._data.get(key)
        if not values:
            return default
        return values[0]

    def getlist(self, key: str) -> list[str]:
        return list(self._data.get(key, []))

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __getitem__(self, key: str) -> str:
        return self._data[key][0]


async def _read_form(request: Request) -> _FormData:
    body = await request.body()
    if not body:
        return _FormData([])
    content_type = request.headers.get("content-type", "").lower()
    if content_type and "application/x-www-form-urlencoded" not in content_type:
        raise HTTPException(status_code=415, detail="unsupported form content type")
    text = body.decode("utf-8", errors="replace")
    return _FormData(parse_qsl(text, keep_blank_values=True))


def _form_text(form: Any, key: str, default: str | None = None) -> str | None:
    value = form.get(key) if form is not None else None
    if value is None:
        return default
    return str(value)


def _form_bool(form: Any, key: str) -> bool:
    if form is None or key not in form:
        return False
    return str(form.get(key)).strip().lower() in {"1", "true", "on", "yes"}


def _form_int(form: Any, key: str, default: int) -> int:
    raw = form.get(key) if form is not None else None
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return int(str(raw).strip())
    except ValueError as exc:
        raise ValueError(f"{key} must be an integer") from exc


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
    public_demo: bool | None = None,
) -> FastAPI:
    config = _LazyConfig(config_path)
    public_demo_flag = _request_public_demo(public_demo)
    facts_mode = os.environ.get("TECHSTACK_PUBLIC_FACTS") == "1"
    if facts_mode and public_demo_flag:
        raise RuntimeError("Select a single public data mode")
    report_options = public_positions.REPORT_OPTIONS if facts_mode else {}
    positions = public_positions.positions() if facts_mode else []
    facts_by_url = {r["url"]: r for r in positions}
    release = {
        "count": len(positions),
        "employers": len({r["board"] for r in positions}),
        "date": max((r["observed"][:10] for r in positions), default=None),
        "by_url": facts_by_url,
    } if facts_mode else None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        url = get_database_url(database_url)
        if facts_mode:
            public_positions.check_database_url(url)
        engine = create_db_engine(url)
        app.state.engine = engine
        app.state.session_factory = create_session_factory(engine)
        app.state.config = config.get()
        app.state.embedder = embedder
        app.state.public_demo = public_demo_flag
        try:
            if facts_mode:
                with app.state.session_factory() as session:
                    public_positions.check(session.scalar(text("SHOW transaction_read_only")) == "on")
                    public_positions.verify_public_database(session, positions)
                weekly.initialize(url)
                app.state.weekly_status = "loading"
                task = asyncio.create_task(weekly.monitor(app, url))
            try:
                yield
            finally:
                if facts_mode:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        finally:
            engine.dispose()

    app = FastAPI(title="Current Tech Stack Summary", lifespan=lifespan)
    app.state.config = config
    app.state.public_demo = public_demo_flag

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ):
        errors = []
        for error in exc.errors():
            errors.append(
                {
                    "loc": [str(part) for part in error.get("loc", ())],
                    "msg": error.get("msg", "invalid value"),
                    "type": error.get("type", "validation_error"),
                }
            )
        return _no_store(JSONResponse({"detail": errors}, status_code=422))

    @app.middleware("http")
    async def private_post_no_store(request: Request, call_next):
        response = await call_next(request)
        if request.method == "POST":
            for key, value in NO_STORE_HEADERS.items():
                response.headers.setdefault(key, value)
        return response

    def page_context(
        request: Request,
        filters: ReportFilters,
        filter_form: dict[str, Any],
        **extra: Any,
    ) -> dict[str, Any]:
        context = {
            "request": request,
            "config": config,
            "filters": filters,
            "filter_form": filter_form,
            "notes": PORTAL_NOTES,
            "release": release,
            "recent_enabled": facts_mode,
            "synthetic": False,
            "provenance_code": None,
            "fixture_id": None,
            "synthetic_notice": "",
            "public_demo": public_demo_flag,
        }
        context.update(extra)
        return context

    if facts_mode:
        from . import demand, recent, weekly

        weekly_view = demand.register(app, templates, lambda request, **kw: page_context(request, ReportFilters(), {}, **kw))

        weekly.register(app, templates, lambda request, **kw: page_context(request, ReportFilters(), {}, **kw))
        recent.register(app, templates, lambda request, **kw: page_context(request, ReportFilters(), {}, **kw))

    def session_scope():
        return request_session_scope(app)

    def legacy_synthetic_info(session: Any) -> dict[str, Any]:
        if facts_mode:
            return {"synthetic": False, "provenance_code": "collected", "fixture_id": None}
        if public_demo_flag:
            _assert_public_demo_database(session)
            return {
                "synthetic": True,
                "provenance_code": SYNTHETIC_DEMO_PROVENANCE,
                "fixture_id": DEMO_FIXTURE_ID,
                "synthetic_notice": SYNTHETIC_NOTICE,
                "public_demo": True,
            }
        return _synthetic_database_info(session)

    @app.get("/", response_class=HTMLResponse)
    def index(
        request: Request,
        location: str | None = None,
        role_regex: str | None = None,
        company: str | None = None,
        include_inactive: bool = False,
    ):
        if (facts_mode and request.query_params.get("mode") != "study"
                and not any(k in request.query_params for k in ("location", "role_regex", "company", "include_inactive"))):
            return weekly_view(request, "trends")
        filters, filter_form = _filters_from_params(
            config, location, role_regex, company, include_inactive
        )
        try:
            with session_scope() as session:
                report = build_skill_report(
                    session,
                    configured_boards=config.boards,
                    options=SkillReportOptions(**report_options, filters=filters, top_n=15),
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
                synthetic_info = legacy_synthetic_info(session)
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
                **synthetic_info,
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
        if facts_mode and request.query_params.get("mode") != "study":
            return weekly_view(request, "trends")
        filters, filter_form = _filters_from_params(
            config, location, role_regex, company, include_inactive
        )
        try:
            with session_scope() as session:
                report = build_skill_report(
                    session,
                    configured_boards=config.boards,
                    options=SkillReportOptions(
                        **report_options,
                        filters=filters, top_n=top, period=period
                    ),
                )
                synthetic_info = legacy_synthetic_info(session)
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
                **synthetic_info,
            ),
        )

    def _jobs_response(
        request: Request,
        filters: ReportFilters,
        filter_form: dict[str, Any],
        *,
        q: str,
        mode: str,
        limit: int,
        search_result: dict[str, Any] | None,
        recent: list[dict[str, Any]],
        error: str | None,
        synthetic_info: dict[str, Any],
        no_store: bool,
    ):
        response = templates.TemplateResponse(
            request,
            "jobs.html",
            page_context(
                request,
                filters,
                filter_form,
                active_nav="jobs",
                q=q,
                mode=mode,
                limit=limit,
                modes=list(SEARCH_MODES),
                search_result=search_result,
                search_text=(
                    render_search_text(search_result) if search_result else ""
                ),
                recent=recent,
                error=error,
                **synthetic_info,
            ),
        )
        return _no_store(response) if no_store else response

    @app.get("/jobs", response_class=HTMLResponse)
    def jobs(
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
            synthetic_info = legacy_synthetic_info(session)
            rows = session.scalars(
                select(JobPosting)
                .where(*_simple_scope(filters))
                .order_by(JobPosting.first_observed_at.desc(), JobPosting.id.desc())
                .limit(25)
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
        return _jobs_response(
            request,
            filters,
            filter_form,
            q="",
            mode="hybrid",
            limit=10,
            search_result=None,
            recent=recent,
            error=None,
            synthetic_info=synthetic_info,
            no_store=False,
        )

    @app.post("/jobs", response_class=HTMLResponse)
    async def jobs_post(request: Request):
        form = await _read_form(request)
        filters, filter_form = _filters_from_params(
            config,
            _form_text(form, "location"),
            _form_text(form, "role_regex"),
            _form_text(form, "company"),
            _form_bool(form, "include_inactive"),
        )
        query = (_form_text(form, "q", "") or "").strip()
        mode = (_form_text(form, "mode", "hybrid") or "hybrid").strip()
        error: str | None = None
        search_result: dict[str, Any] | None = None
        recent: list[dict[str, Any]] = []
        try:
            limit = _form_int(form, "limit", 10)
        except ValueError as exc:
            limit = 10
            error = str(exc)
        with session_scope() as session:
            synthetic_info = legacy_synthetic_info(session)
            if query and error is None:
                try:
                    search_result = search_postings(
                        session,
                        query,
                        options=SearchOptions(
                            **report_options,
                            filters=filters, mode=mode, limit=limit
                        ),
                        embedder=app.state.embedder,
                    )
                except ValueError as exc:
                    error = str(exc)
            elif error is None:
                rows = session.scalars(
                    select(JobPosting)
                    .where(*_simple_scope(filters))
                    .order_by(JobPosting.first_observed_at.desc(), JobPosting.id.desc())
                    .limit(max(1, min(limit, 25)))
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
        return _jobs_response(
            request,
            filters,
            filter_form,
            q=query,
            mode=mode,
            limit=limit,
            search_result=search_result,
            recent=recent,
            error=error,
            synthetic_info=synthetic_info,
            no_store=True,
        )

    def _learning_response(
        request: Request,
        filters: ReportFilters,
        filter_form: dict[str, Any],
        *,
        skills_value: str,
        role_value: str,
        years_value: str,
        report: dict[str, Any] | None,
        error: str | None,
        profile_present: bool,
        top: int,
        synthetic_info: dict[str, Any],
    ):
        response = templates.TemplateResponse(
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
                profile_present=profile_present,
                top=top,
                **synthetic_info,
            ),
        )
        return _no_store(response)

    @app.get("/learning", response_class=HTMLResponse)
    def learning(
        request: Request,
        location: str | None = None,
        role_regex: str | None = None,
        company: str | None = None,
        include_inactive: bool = False,
    ):
        filters, filter_form = _filters_from_params(
            config, location, role_regex, company, include_inactive
        )
        profile = LearningProfile() if public_demo_flag or facts_mode else load_profile()
        with session_scope() as session:
            synthetic_info = legacy_synthetic_info(session)
        return _learning_response(
            request,
            filters,
            filter_form,
            skills_value=", ".join(profile.skills),
            role_value=profile.target_role or "",
            years_value=(
                f"{profile.years_experience:g}"
                if profile.years_experience is not None
                else ""
            ),
            report=None,
            error=None,
            profile_present=bool(
                profile.skills
                or profile.target_role
                or profile.years_experience is not None
            ),
            top=10,
            synthetic_info=synthetic_info,
        )

    @app.post("/learning", response_class=HTMLResponse)
    async def learning_post(request: Request):
        form = await _read_form(request)
        filters, filter_form = _filters_from_params(
            config,
            _form_text(form, "location"),
            _form_text(form, "role_regex"),
            _form_text(form, "company"),
            _form_bool(form, "include_inactive"),
        )
        skills_value = _form_text(form, "skills", "") or ""
        role_value = _form_text(form, "role", "") or ""
        years_value = _form_text(form, "years", "") or ""
        report: dict[str, Any] | None = None
        error: str | None = None
        top = 10
        try:
            top = _form_int(form, "top", 10)
            user_skills = parse_skills_text(skills_value)
            target_role = role_value.strip() or None
            years_experience = _years_value(years_value)
            with session_scope() as session:
                synthetic_info = legacy_synthetic_info(session)
                report = build_learning_report(
                    session,
                    **report_options,
                    configured_boards=config.boards,
                    filters=filters,
                    user_skills=user_skills,
                    target_role=target_role,
                    years_experience=years_experience,
                    top_n=top,
                )
        except ValueError as exc:
            error = str(exc)
            with session_scope() as session:
                synthetic_info = legacy_synthetic_info(session)
        return _learning_response(
            request,
            filters,
            filter_form,
            skills_value=skills_value,
            role_value=role_value,
            years_value=years_value,
            report=report,
            error=error,
            profile_present=False,
            top=top,
            synthetic_info=synthetic_info,
        )

    def _ask_response(
        request: Request,
        filters: ReportFilters,
        filter_form: dict[str, Any],
        *,
        question: str,
        llm: bool,
        limit: int,
        result: dict[str, Any] | None,
        error: str | None,
        llm_note: str | None,
        synthetic_info: dict[str, Any],
    ):
        response = templates.TemplateResponse(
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
                **synthetic_info,
            ),
        )
        return _no_store(response)

    @app.get("/ask", response_class=HTMLResponse)
    def ask(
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
            synthetic_info = legacy_synthetic_info(session)
        return _ask_response(
            request,
            filters,
            filter_form,
            question="",
            llm=False,
            limit=5,
            result=None,
            error=None,
            llm_note=None,
            synthetic_info=synthetic_info,
        )

    @app.post("/ask", response_class=HTMLResponse)
    async def ask_post(request: Request):
        form = await _read_form(request)
        filters, filter_form = _filters_from_params(
            config,
            _form_text(form, "location"),
            _form_text(form, "role_regex"),
            _form_text(form, "company"),
            _form_bool(form, "include_inactive"),
        )
        question = (_form_text(form, "q", "") or "").strip()
        llm = not facts_mode and _form_bool(form, "llm")
        error: str | None = None
        result: dict[str, Any] | None = None
        llm_note: str | None = None
        try:
            limit = _form_int(form, "limit", 5)
        except ValueError as exc:
            limit = 5
            error = str(exc)
        with session_scope() as session:
            synthetic_info = legacy_synthetic_info(session)
            if question and error is None:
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
                    result = answer_question(
                        session,
                        question,
                        configured_boards=config.boards,
                        options=QuestionOptions(
                            **report_options,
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
        return _ask_response(
            request,
            filters,
            filter_form,
            question=question,
            llm=llm,
            limit=limit,
            result=result,
            error=error,
            llm_note=llm_note,
            synthetic_info=synthetic_info,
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
                options=SkillReportOptions(**report_options, filters=filters, top_n=10),
            )
            learning_report = build_learning_report(
                session,
                **report_options,
                configured_boards=config.boards,
                filters=filters,
                user_skills=("Python", "SQL"),
                target_role=None,
                years_experience=2,
                top_n=5,
            )
            synthetic_info = legacy_synthetic_info(session)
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
                **synthetic_info,
            ),
        )

    def _compare_empty_response(
        request: Request,
        *,
        snapshot_id_param: str | None = None,
        changed_only: bool = False,
        no_store: bool = True,
    ):
        response = templates.TemplateResponse(
            request,
            "compare.html",
            page_context(
                request,
                ReportFilters(),
                {},
                active_nav="compare",
                empty=True,
                dataset=None,
                result=None,
                ranking=None,
                exercise=None,
                error=None,
                reported_text="",
                candidate_choices=[],
                selected_trial_keys=set(),
                display_names={},
                changed_only=changed_only,
                changed_count=0,
                jobs_to_show=[],
                reset_url="/compare",
                snapshot_id_param=snapshot_id_param,
                sample_mode=False,
                show_global_synthetic_banner=False,
            ),
        )
        return _no_store(response) if no_store else response

    def _compare_response(
        request: Request,
        *,
        dataset: dict[str, Any] | None,
        reported_value: str,
        trial_values: Sequence[Any],
        find_pair: bool,
        changed_only: bool,
        no_store: bool,
    ):
        if dataset is None:
            return _compare_empty_response(
                request,
                changed_only=changed_only,
                no_store=no_store,
            )
        cohorts = tuple(dataset["cohorts"])
        reported_clean = reported_value.strip()
        error: str | None = None
        try:
            trial_keys = normalize_trial_skills(trial_values)
        except ValueError as exc:
            error = str(exc)
            trial_keys = ()

        ranking = None
        if find_pair and error is None:
            try:
                ranking = rank_skill_pairs(
                    dataset["jobs"],
                    cohorts=cohorts,
                    reported_profile=reported_clean,
                    candidate_skills=dataset["candidate_skills"],
                )
                if ranking.suppressed:
                    error = ranking.reason
                elif ranking.pairs:
                    trial_keys = ranking.pairs[0].trial_skills
            except ValueError as exc:
                error = str(exc)

        try:
            result = compare_jobs(
                dataset["jobs"],
                cohorts=cohorts,
                reported_profile=reported_clean,
                trial_skills=trial_keys,
            )
        except ValueError as exc:
            error = error or str(exc)
            result = compare_jobs(
                dataset["jobs"],
                cohorts=cohorts,
                reported_profile="",
                trial_skills=(),
            )
            reported_clean = ""
            trial_keys = ()

        exercise = build_weekend_exercise(
            trial_keys, reported_profile=reported_clean
        )
        display_names = {normalize_skill(name)[0]: name for name in dataset["candidate_skills"]}
        for key in (*result.reported_skills, *result.trial_skills):
            display_names.setdefault(key, _display_skill_name(key))
        for job in result.jobs:
            for group in job.required_groups:
                for skill in group:
                    display_names.setdefault(skill, _display_skill_name(skill))
            for group in job.unresolved_groups:
                for skill in group:
                    display_names.setdefault(skill, _display_skill_name(skill))
            for skill in (
                *job.preferred_skills,
                *job.duties,
                *job.examples,
            ):
                display_names.setdefault(skill, _display_skill_name(skill))

        candidate_choices = []
        for raw_name in dataset["candidate_skills"]:
            key = normalize_skill(str(raw_name))[0]
            if not key:
                continue
            candidate_choices.append(
                {"key": key, "name": display_names[key]}
            )
        jobs_to_show = [
            job
            for job in result.jobs
            if (job.changed if changed_only else True)
        ]
        sample_mode = dataset.get("data_mode") == "sample"
        snapshot_id_param = (
            None if sample_mode else str(dataset["snapshot_id"])
        )
        reset_url = (
            "/compare?mode=sample"
            if sample_mode
            else f"/compare?snapshot_id={dataset['snapshot_id']}"
        )
        synthetic = bool(dataset.get("synthetic", False))
        response = templates.TemplateResponse(
            request,
            "compare.html",
            page_context(
                request,
                ReportFilters(),
                {},
                active_nav="compare",
                empty=False,
                dataset=dataset,
                result=result,
                ranking=ranking,
                exercise=exercise,
                error=error,
                reported_text=reported_clean,
                candidate_choices=candidate_choices,
                selected_trial_keys=set(result.trial_skills),
                display_names=display_names,
                changed_only=changed_only,
                changed_count=len(result.changed_posting_ids),
                jobs_to_show=jobs_to_show,
                reset_url=reset_url,
                snapshot_id_param=snapshot_id_param,
                sample_mode=sample_mode,
                synthetic=synthetic,
                provenance_code=dataset.get("provenance_code"),
                fixture_id=dataset.get("fixture_id"),
                synthetic_notice=(
                    SYNTHETIC_NOTICE if synthetic else ""
                ),
                show_global_synthetic_banner=False,
            ),
        )
        return _no_store(response) if no_store else response

    @app.get("/compare", response_class=HTMLResponse)
    def compare(
        request: Request,
        mode: str | None = None,
        snapshot_id: str | None = None,
    ):
        if facts_mode and mode not in ("sample", "study") and snapshot_id is None:
            return weekly_view(request, "compare")
        # GET is reserved for blank pages and public fixture/snapshot selection.
        # Personal inputs (reported skills, trials, find_pair) are accepted only
        # through POST so they never appear in URLs or access logs.
        sample_mode = (mode == "sample") or (snapshot_id == SAMPLE_SNAPSHOT_ID)
        dataset = _compare_page_dataset(
            app,
            sample_mode=sample_mode,
            snapshot_id=snapshot_id,
        )
        return _compare_response(
            request,
            dataset=dataset,
            reported_value="",
            trial_values=(),
            find_pair=False,
            changed_only=False,
            no_store=True,
        )

    @app.post("/compare", response_class=HTMLResponse)
    async def compare_post(request: Request):
        form = await _read_form(request)
        mode_form = (_form_text(form, "mode", "") or "").strip()
        snapshot_id_form = (_form_text(form, "snapshot_id", "") or "").strip() or None
        sample_mode = (mode_form == "sample") or (
            snapshot_id_form == SAMPLE_SNAPSHOT_ID
        )
        dataset = _compare_page_dataset(
            app,
            sample_mode=sample_mode,
            snapshot_id=snapshot_id_form,
        )
        reported_value = (
            _form_text(form, "reported_profile")
            or _form_text(form, "reported", "")
            or ""
        )
        trial_values: list[Any] = list(form.getlist("trial"))
        for extra_key in ("trials", "trial_skills"):
            raw = _form_text(form, extra_key)
            if raw:
                trial_values.append(raw)
        return _compare_response(
            request,
            dataset=dataset,
            reported_value=reported_value,
            trial_values=trial_values,
            find_pair=_form_bool(form, "find_pair"),
            changed_only=_form_bool(form, "changed_only"),
            no_store=True,
        )

    @app.get("/compare/changes", response_class=HTMLResponse)
    def compare_changes(
        request: Request,
        scope: str = "us_de_ai",
        newer_snapshot_id: int | None = None,
    ):
        if facts_mode and request.query_params.get("mode") != "study" and newer_snapshot_id is None:
            return weekly_view(request, "trends")
        try:
            with session_scope() as session:
                session.execute(text("SET TRANSACTION READ ONLY"))
                if public_demo_flag:
                    _assert_public_demo_database(session)
                changes = compute_snapshot_changes(
                    session,
                    scope_id=scope,
                    newer_snapshot_id=newer_snapshot_id,
                    public_only=public_demo_flag,
                )
        except SnapshotError as exc:
            raise HTTPException(
                status_code=400,
                detail="changes unavailable for the requested parameters",
            ) from exc
        return templates.TemplateResponse(
            request,
            "compare_changes.html",
            page_context(
                request,
                ReportFilters(),
                {},
                active_nav="compare_changes",
                changes=changes,
                scope_id=scope,
                show_global_synthetic_banner=False,
            ),
        )

    def _replay_fixture_path() -> Path:
        candidate = Path(DEFAULT_REPLAY_FIXTURE_PATH)
        if candidate.exists():
            return candidate
        return Path(__file__).resolve().parents[2] / DEFAULT_REPLAY_FIXTURE_PATH

    @app.get("/replay", response_class=HTMLResponse)
    def replay(request: Request):
        try:
            fixture = load_replay_fixture(_replay_fixture_path())
            report = build_replay_report(fixture)
        except ReplayError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return templates.TemplateResponse(
            request,
            "replay.html",
            page_context(
                request,
                ReportFilters(),
                {},
                active_nav="replay",
                report=report,
            ),
        )

    @app.get("/replay/blind-review", response_class=HTMLResponse)
    def replay_blind_review(
        request: Request, posting_id: str | None = None
    ):
        try:
            fixture = load_replay_fixture(_replay_fixture_path())
            report = build_replay_report(fixture)
        except ReplayError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        chosen_id = posting_id
        if not chosen_id and report.get("drilldown"):
            chosen_id = report["drilldown"]["posting_id"]
        job = next(
            (
                item
                for item in fixture["jobs"]
                if item["posting_id"] == chosen_id
            ),
            None,
        )
        if job is None:
            raise HTTPException(
                status_code=404, detail="posting not found in replay fixture"
            )
        return templates.TemplateResponse(
            request,
            "replay_blind.html",
            page_context(
                request,
                ReportFilters(),
                {},
                active_nav="replay",
                job=job,
                provenance=report["provenance"],
                review_status=report["review_status"],
            ),
        )

    @app.post("/api/compare")
    def api_compare(payload: CompareRequest):
        snapshot_id_raw = payload.snapshot_id
        snapshot_id = (
            str(snapshot_id_raw).strip()
            if snapshot_id_raw is not None
            else None
        )
        # payload.synthetic is accepted for compatibility but intentionally
        # ignored for dataset selection: it must never turn a database snapshot
        # into the in-memory sample, or vice versa.
        sample_mode = bool(payload.sample) or snapshot_id == SAMPLE_SNAPSHOT_ID
        if not sample_mode and not snapshot_id:
            raise HTTPException(
                status_code=400,
                detail="snapshot_id is required (or use sample mode)",
            )
        dataset = (
            sample_dataset()
            if sample_mode
            else _live_snapshot_dataset(app, snapshot_id or "")
        )
        try:
            cohorts = _compare_cohorts(
                _first_present(payload, "cohorts"), dataset["cohorts"]
            )
            missing_cohorts = [
                cohort
                for cohort in cohorts
                if cohort not in dataset["cohorts"]
            ]
            if missing_cohorts:
                raise ValueError("unknown cohort(s) requested")
            reported = _first_present(
                payload,
                "reported_profile",
                "reported_skills",
                "reported_keys",
                "profile",
            )
            if reported is None:
                reported = ""
            trials = _first_present(
                payload, "trial_skills", "trial_keys", "trials"
            )
            if trials is None:
                trials = ()
            result = compare_jobs(
                dataset["jobs"],
                cohorts=cohorts,
                reported_profile=reported,
                trial_skills=trials,
            )
            exercise = build_weekend_exercise(
                result.trial_skills, reported_profile=result.reported_skills
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        body = result.to_dict()
        synthetic = bool(dataset.get("synthetic", False))
        data_mode = dataset.get("data_mode")
        synthetic_notice = (
            SAMPLE_NOTICE
            if data_mode == "sample"
            else (SYNTHETIC_NOTICE if synthetic else "")
        )
        body.update(
            {
                "snapshot_id": dataset["snapshot_id"],
                "data_mode": data_mode,
                "synthetic": synthetic,
                "provenance": dataset.get("provenance"),
                "provenance_code": dataset.get("provenance_code"),
                "fixture_id": dataset.get("fixture_id"),
                "synthetic_notice": synthetic_notice,
                "coverage": dataset.get("coverage"),
                "changed_representative_ids": list(
                    result.changed_posting_ids
                ),
                "exercise": exercise,
            }
        )
        return _no_store(JSONResponse(body))

    @app.get("/api/snapshots/{snapshot_id}/coverage")
    def api_snapshot_coverage(snapshot_id: str):
        dataset = (
            sample_dataset()
            if snapshot_id == SAMPLE_SNAPSHOT_ID
            else _live_snapshot_dataset(app, snapshot_id)
        )
        payload = {
            key: value
            for key, value in dataset.items()
            if key not in ("jobs", "candidate_skills")
        }
        return _no_store(JSONResponse(payload))

    @app.get("/api/snapshots/{snapshot_id}/postings/{posting_id}")
    def api_snapshot_posting(snapshot_id: str, posting_id: str):
        detail = _snapshot_posting_detail(app, snapshot_id, posting_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="posting not found")
        if facts_mode and snapshot_id != SAMPLE_SNAPSHOT_ID:
            row = facts_by_url[detail["url"]]
            detail["fact_source"] = {
                "description": "Normalized summary. Evidence offsets refer to the summary.",
                "original_greenhouse_hash": row["source_hash"],
                "lines_in_normalized_original": row["groups"],
                "min_years": row["years"],
                "years_line": row["years_line"],
            }
        return _no_store(JSONResponse(detail))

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
                synthetic_info = legacy_synthetic_info(session)
                report = build_skill_report(
                    session,
                    configured_boards=config.boards,
                    options=SkillReportOptions(
                        **report_options,
                        filters=filters, top_n=top, period=period
                    ),
                )
                report = _with_synthetic_metadata(report, synthetic_info)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _no_store(JSONResponse(report))

    @app.post("/api/search")
    def api_search(payload: SearchRequest):
        filters, _ = _filters_from_params(
            config,
            payload.location,
            payload.role_regex,
            payload.company,
            payload.include_inactive,
        )
        try:
            with session_scope() as session:
                synthetic_info = legacy_synthetic_info(session)
                result = search_postings(
                    session,
                    payload.q,
                    options=SearchOptions(
                        **report_options,
                        filters=filters,
                        mode=payload.mode,
                        limit=payload.limit,
                    ),
                    embedder=app.state.embedder,
                )
                result = _with_synthetic_metadata(result, synthetic_info)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _no_store(JSONResponse(result))

    @app.post("/api/learning")
    def api_learning(payload: LearningRequest):
        filters, _ = _filters_from_params(
            config,
            payload.location,
            payload.role_regex,
            payload.company,
            payload.include_inactive,
        )
        raw_skills = payload.skills
        if isinstance(raw_skills, list):
            skills_text = ", ".join(str(item) for item in raw_skills)
        elif raw_skills is None:
            skills_text = ""
        else:
            skills_text = str(raw_skills)
        raw_years = payload.years
        years_text = (
            None
            if raw_years is None or str(raw_years).strip() == ""
            else str(raw_years)
        )
        try:
            with session_scope() as session:
                synthetic_info = legacy_synthetic_info(session)
                report = build_learning_report(
                    session,
                    **report_options,
                    configured_boards=config.boards,
                    filters=filters,
                    user_skills=parse_skills_text(skills_text),
                    target_role=(payload.role or "").strip() or None,
                    years_experience=_years_value(years_text),
                    top_n=payload.top,
                )
                report = _with_synthetic_metadata(report, synthetic_info)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _no_store(JSONResponse(report))

    @app.post("/api/ask")
    def api_ask(payload: AskRequest):
        filters, _ = _filters_from_params(
            config,
            payload.location,
            payload.role_regex,
            payload.company,
            payload.include_inactive,
        )
        try:
            with session_scope() as session:
                synthetic_info = legacy_synthetic_info(session)
                result = answer_question(
                    session,
                    payload.q,
                    configured_boards=config.boards,
                    options=QuestionOptions(
                        **report_options,
                        filters=filters, search_limit=payload.limit
                    ),
                    embedder=app.state.embedder,
                )
                result = _with_synthetic_metadata(result, synthetic_info)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _no_store(JSONResponse(result))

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

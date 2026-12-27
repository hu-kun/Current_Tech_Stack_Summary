"""Weekly aggregates, gaps, title filters and archive recovery."""
from datetime import datetime, timedelta, timezone
from unittest import TestCase
from unittest.mock import MagicMock, patch
from types import SimpleNamespace
from fastapi import HTTPException
from techstack import weekly
from techstack.demand import analyze, combined, job_type, report, stamp

END=datetime(2026,12,26,22,tzinfo=timezone.utc)
WEEK=timedelta(weeks=1)


def job(day=END, title="Analytics Engineer", country="US", status="classified",
        labels=(("Python","required"),("SQL","preferred"))):
    return dict(country=country, status=status, title=title, company="Fixture",
                date=day.isoformat(), location="Remote", url="https://example.test/",
                claims=[dict(skill=name,kind=kind) for name,kind in labels])


def snapshot(*items):
    return dict(failed_boards=0,jobs=list(items))


def by_skill(data,name="Python"):
    return next(x for x in data["ranking"] if x["skill"]==name)


class Demand(TestCase):
    def test_joint_filters(self):
        data=snapshot(job(),job(title="Machine Learning Engineer"),job(country="SG"),
                      job(country="SG",title="DevOps Engineer"))
        result=analyze([(END,data)],"SG","data-engineering","either")
        self.assertEqual(len(result["jobs"]),1)
        self.assertEqual(by_skill(result,"SQL")["share"],100)
        self.assertEqual(result["jobs"][0]["required"],["Python"])
        self.assertEqual(job_type("Senior Security Engineer"),"security")
        self.assertEqual(job_type("Software Engineer, Data Infrastructure"),"data-engineering")
        self.assertEqual(job_type("ML Engineer II"),"ai-ml")
        self.assertEqual(job_type("Unrecognized opening"),"other")

    def test_denominator_and_deduplication(self):
        data=snapshot(job(labels=[("SQL","required")]*2), job(status="no_hits",labels=[]),
                      job(status="partial"),job(status="failed"),job(labels=[("SQL","example")]))
        result=analyze([(END,data)])
        self.assertEqual(result["weeks"][0]["excluded"],2)
        self.assertEqual(by_skill(result,"SQL")["count"],1)
        self.assertAlmostEqual(by_skill(result,"SQL")["share"],100/3)
        self.assertIsNone(by_skill(result)["delta"])

    def test_change_is_percentage_points(self):
        before=snapshot(job(END-WEEK),job(END-WEEK,labels=[]))
        after=snapshot(job(),job(),job(),job(labels=[]))
        result=analyze([(END-WEEK,before),(END,after)])
        self.assertEqual(by_skill(result)["delta"],25)
        self.assertEqual(by_skill(result,"SQL")["count"],0)
        result=analyze([(END,after)],metric="preferred")
        self.assertEqual(by_skill(result,"SQL")["count"],3)
        self.assertEqual(by_skill(result)["count"],0)

    def test_missing_and_empty_are_not_zero(self):
        earlier=snapshot(job(END-WEEK*2))
        for previous in [None,snapshot(job(END-WEEK,country="SG"))]:
            r=analyze([(END-WEEK*2,earlier),(END-WEEK,previous),(END,snapshot(job()))],country="US")
            self.assertIsNone(by_skill(r)["delta"])
        empty=analyze([(END,earlier)],country="DE")
        self.assertIsNone(by_skill(empty)["share"])
        self.assertEqual(empty["jobs"],[])

    def test_daily_bins_and_boundary(self):
        data=snapshot(job(END-WEEK+timedelta(seconds=1)),job(END-timedelta(days=1)),job(END))
        result=analyze([(END,data)])
        self.assertEqual([p["total"] for p in result["daily"]],[1,0,0,0,0,1,1])
        self.assertEqual(stamp(END),"2026-12-27")
        self.assertEqual(result["daily"][0]["date"],"2026-12-20")

    def test_earlier_archive_and_gaps(self):
        app=MagicMock()
        db=app.state.session_factory.return_value.__enter__.return_value
        db.scalars.return_value.all.return_value=[END+2*WEEK,END]
        db.execute.return_value=[SimpleNamespace(cutoff=d,payload=snapshot(job(d))) for d in (END,END+2*WEEK)]
        self.assertTrue(report(app,{})["weeks"][1]["missing"])
        self.assertEqual(len(report(app,{"week":stamp(END)})["weeks"]),1)
        for k in ["country","job_type","week","metric"]:
            self.assertRaises(HTTPException,report,app,{k:"invalid"})

    def test_restore_missing_only(self):
        with patch.object(weekly,"writer") as writer, patch.object(weekly,"save") as save, patch.object(weekly.httpx,"Client") as client:
            get=client.return_value.__enter__.return_value.get
            latest=END+3*WEEK
            save.return_value=latest
            writer.return_value.__enter__.return_value.execute.return_value=[(latest,),(END+WEEK,)]
            self.assertEqual(weekly.sync("test"),"ready")
            self.assertEqual([c.args[0].split("/")[-1] for c in get.call_args_list],
                             ["latest.json","2027-01-10.json","2026-12-27.json"])

    def test_combined_uses_id_or_url_before_filtering(self):
        weekly_job=dict(job(), source="greenhouse", id="10", url="https://example.test/a")
        originals=[dict(job(END-WEEK), model="MiniLM", id=i, url="https://example.test/"+url)
                   for i,url in [(10,"moved"), (11,"a"), (12,"b")]]
        baseline=dict(start=END-2*WEEK, end=END, jobs=originals)
        result=combined([(END,snapshot(weekly_job))], baseline)
        self.assertEqual(result["overlap"],2)
        self.assertEqual(result["sources"],{"MiniLM":1,"DeepSeek":1})
        self.assertEqual(result["current"]["total"],2)
        self.assertEqual([r["total"] for r in result["weeks"]],[1,1])
        self.assertEqual(sum(r["total"] for r in result["daily"]),2)
        self.assertEqual(by_skill(result)["count"],2)
        self.assertIsNone(by_skill(result)["delta"])

    def test_combined_honors_gaps_and_countries(self):
        singapore=dict(job(country="SG"),source="ash",id="10",url="https://example.test/a")
        old=dict(job(END-WEEK*2),model="MiniLM",id=10,url="https://example.test/b")
        baseline=dict(start=END-3*WEEK,end=END-2*WEEK,jobs=[old])
        result=combined([(END,snapshot(singapore))],baseline,country="SG")
        self.assertEqual([r["total"] for r in result["weeks"]],[None,None,1])
        self.assertEqual(result["overlap"],0)
        self.assertEqual(result["current"]["total"],1)

    def test_combined_honors_rolling_window(self):
        old=dict(job(END-12*WEEK),model="MiniLM",id=10)
        baseline=dict(start=END-14*WEEK,end=END-12*WEEK,jobs=[old])
        result=combined([(END,snapshot())],baseline)
        self.assertEqual(len(result["weeks"]),12)
        self.assertEqual(result["jobs"],[])

"""Weekly aggregates, gaps, title filters and archive recovery."""
from datetime import datetime, timedelta, timezone
from unittest import TestCase
from unittest.mock import MagicMock, patch
from types import SimpleNamespace
from fastapi import HTTPException
from techstack import weekly
from techstack.demand import analyze, job_type, report, stamp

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

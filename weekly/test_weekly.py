from datetime import datetime, timezone, timedelta
from unittest import TestCase, mock
import json
import run
import recheck
from sources import HERE, country, allocate, distinct

T = datetime(2026,12,26,22,tzinfo=timezone.utc)


class Weekly(TestCase):
    def test_plan(self):
        p=json.loads((HERE/"plan.json").read_text())
        self.assertEqual(p["quotas"],allocate(p["sample"]))
        self.assertEqual(sum(p["quotas"].values()),300)
        self.assertEqual(set(p["quotas"]),set(run.CODES))

    def test_off_peak_boundaries(self):
        monday = T + timedelta(hours=26)
        for h, m, s, allowed in [
            (0,59,59,True), (1,0,0,False), (3,59,59,False), (4,0,0,True),
            (5,59,59,True), (6,0,0,False), (9,59,59,False), (10,0,0,True),
            (23,59,59,True),
        ]:
            when = monday.replace(hour=h, minute=m, second=s)
            with self.subTest(when=when):
                self.assertEqual(run.off_peak(when), allowed)
                self.assertEqual(run.off_peak(when.astimezone(timezone(timedelta(hours=8)))), allowed)
                if allowed:
                    self.assertEqual(run.slot(when), T)
                else:
                    self.assertRaises(RuntimeError,run.slot,when)

    def test_slot_changes_only_at_sunday_six_beijing(self):
        for hour in range(24):
            self.assertTrue(run.off_peak(T.replace(hour=hour)))
            self.assertTrue(run.off_peak((T+timedelta(days=1)).replace(hour=hour)))
        self.assertEqual(run.slot(T-timedelta(seconds=1)),T-timedelta(days=7))
        self.assertEqual(run.slot(T),T)
        self.assertEqual(run.slot(T+timedelta(weeks=1,seconds=-1)),T)
        self.assertEqual(run.slot(T+timedelta(weeks=1)),T+timedelta(weeks=1))

    def test_public_holidays_and_unknown_year(self):
        for day in ["2026-10-01", "2027-01-01", "2027-02-05", "2027-06-09"]:
            self.assertTrue(run.off_peak(datetime.fromisoformat(day+"T02:00:00+00:00")))
        for day in ["2027-02-04", "2027-02-15", "2028-01-03"]:
            self.assertFalse(run.off_peak(datetime.fromisoformat(day+"T02:00:00+00:00")))

    def test_delayed_start_keeps_sunday_cutoff(self):
        late=datetime.fromisoformat("2026-12-27T01:16:35+00:00")
        self.assertEqual(run.slot(late), T)
        local=datetime.fromisoformat("2026-12-28T00:34:50+08:00")
        self.assertEqual(run.slot(local), T)
        self.assertEqual(run.publication_day(local,"Retry weekly jobs for 2026-12-27"),"2026-12-27")
        self.assertRaises(ValueError,run.publication_day,local,"Retry weekly jobs for 2026-12-20")
        self.assertEqual(run.slot(T+timedelta(days=7)), T+timedelta(days=7))
        self.assertRaises(ValueError,run.slot,T.replace(tzinfo=None))

    def test_rescan_counts_and_privacy(self):
        def live(key):
            return dict(source="ash", id=key, body="private"+key)
        def archived(key):
            return dict(source="ash", id=key, digest=run.sha256(("private"+key).encode()).hexdigest())
        old = [archived("a"), archived("b"), archived("c")]
        new = [live("a"), dict(live("b"),body="changed text"), live("d")]
        report = recheck.compare(old, new)
        self.assertIn("1 unchanged, 1 changed, 1 only in rescan, 1 only in archive",report)
        self.assertNotIn("private", report)
        self.assertRaises(ValueError, recheck.compare, old, [])
        self.assertRaises(ValueError, recheck.compare, old, new+new)

    def test_location(self):
        for a,b in [("London, UK","GB"),("Berlin","DE"),("Toronto","CA"),("Sydney","AU"),
                    ("Singapore","SG"),("Seattle, WA","US"),("Hanoi OR Ho Chi Minh City",None),
                    ("London or New York",None),("Remote",None)]:
            self.assertEqual(country(a),b)

    def test_window(self):
        r=dict(url="x",source="ash",id="1",company="A",title="Software engineer",
               country="GB",location="London",date=T.isoformat())
        self.assertEqual(list(distinct([r,r],T-timedelta(days=7),T)),[r])
        self.assertEqual(list(distinct([r],T,T+timedelta(days=7))),[])

    @mock.patch.dict("os.environ",{"DEEPSEEK_API_KEY":"unit-test-only"})
    @mock.patch("run.now",return_value=T)
    def test_budget_and_time(self,clock):
        client=mock.Mock()
        b=run.Budget(T,client)
        b.reserved=run.LIMIT-1
        self.assertRaises(RuntimeError,b.classify,["Python"])
        b.reserved=0
        clock.return_value=T+timedelta(hours=27)
        self.assertRaises(RuntimeError,b.classify,["Python"])
        clock.return_value=T+timedelta(weeks=1)
        self.assertRaises(RuntimeError,b.classify,["Python"])
        self.assertEqual(b.reserved,0)
        client.post.assert_not_called()
        self.assertLess(300*(3*(5200+len(run.SYSTEM.encode())+1024)+12*run.MAX_OUTPUT),run.LIMIT)

    @mock.patch.dict("os.environ",{"DEEPSEEK_API_KEY":"test-only"})
    @mock.patch("run.now",return_value=T)
    def test_allowlist(self,clock):
        client=mock.Mock()
        response=client.post.return_value
        response.status_code=200
        def body(code):
            return {"usage":{"prompt_tokens":42,"completion_tokens":8},
                    "choices":[{"message":{"content":json.dumps({"codes":[code]})}}]}
        b=run.Budget(T,client)
        response.json.return_value=body("malicious free text")
        self.assertIsNone(b.classify(["Python"]))
        response.json.return_value=body("R")
        self.assertEqual(b.classify(["Python"]),["R"])
        self.assertEqual(b.calls,2)
        self.assertGreater(b.reserved,0)
        self.assertNotIn("@",str(run.fragments("Python at someone@example.org")))

    def test_failure_and_abstention(self):
        b=mock.Mock()
        b.classify.return_value=None
        row=dict.fromkeys(["source","id","company","title","location","country","date","url"],"test")
        self.assertEqual(run.public(dict(row,body="none"),b)["status"],"no_hits")
        result=run.public(dict(row,body="SQL"),b)
        self.assertEqual(result["status"],"failed")
        self.assertNotIn("body",result)

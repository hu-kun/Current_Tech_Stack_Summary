from datetime import datetime, timezone, timedelta
from unittest import TestCase, mock
import json
import run
from sources import HERE, country, allocate, distinct

T = datetime(2026,12,26,22,tzinfo=timezone.utc)


class Weekly(TestCase):
    def test_plan(self):
        p=json.loads((HERE/"plan.json").read_text())
        self.assertEqual(p["quotas"],allocate(p["sample"]))
        self.assertEqual(sum(p["quotas"].values()),300)
        self.assertEqual(set(p["quotas"]),set(run.CODES))

    def test_slot(self):
        self.assertEqual(run.slot(T),T)
        self.assertEqual(run.slot(T+timedelta(minutes=179)),T)
        for dt in [-1,180,400,1000]:
            self.assertRaises(RuntimeError,run.slot,T+timedelta(minutes=dt))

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
        clock.return_value=T+timedelta(hours=3)
        self.assertRaises(RuntimeError,b.classify,["Python"])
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

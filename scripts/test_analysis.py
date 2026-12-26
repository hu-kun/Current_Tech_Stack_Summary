"""Offline validation, including failure cases. Run with PYTHONPATH=src."""
import json
from pathlib import Path
from unittest import TestCase

from analyze_jobs import score, validate, summarize
from context_model import mentions
from techstack.weekly import PLAN, validate as check_week


class Evaluation(TestCase):
    def test_score(self):
        self.assertEqual(score({1,2},{1,3})["f1"],.5)
        self.assertIsNone(score(set(),set())["precision"])

    def test_section(self):
        m=list(mentions("Requirements\n- AWS or Azure\nBonus\n- SQL"))
        self.assertEqual([r["section"] for r in m],["required","required","preferred"])

    def test_evidence(self):
        j=dict(id=1,text="Python",digest="hash",observed="time")
        m=dict(next(mentions(j["text"])),kind="required",score=.8)
        self.assertEqual(summarize(j,[m])["claims"][0]["line"],1)
        self.assertRaises(ValueError,summarize,j,[dict(m,end=4)])

    def test_leakage(self):
        jobs=[dict(id=i,digest=str(i),company="same",title="test",board="b") for i in (1,2)]
        records={str(i):dict(digest=str(i),split=s,labels=[]) for i,s in [(1,"train"),(2,"test")]}
        self.assertRaises(ValueError,validate,jobs,{1:[],2:[]},records)

    def test_public(self):
        d=json.loads(Path("config/analysis/2026-12-26.json").read_text())
        self.assertEqual(len({j["digest"] for j in d["jobs"]}),500)
        self.assertEqual(sum(sum(c.values()) for c in d["evaluation"]["confusion"].values()),
                         d["evaluation"]["test_mentions"])
        for j in d["jobs"]:
            self.assertEqual(set(j),{"id","digest","observed","claims"})
            for c in j["claims"]:
                self.assertEqual(set(c),{"skill","kind","start","end","line","choice_cue"})

    def test_week(self):
        row=dict(source="greenhouse",id="123",company="Example",country="US",title="Data engineer",
                 location="Boston",url="https://example.com/jobs/123",date="2020-12-18T19:00:00+00:00",
                 digest="a"*64,status="no_hits",claims=[])
        data=dict(version=1,end="2020-12-19T22:00:00+00:00",quotas=PLAN["quotas"],model="deepseek-flash",
                  failed_boards=0,calls=0,reserved_units=0,jobs=[row])
        check_week(data)
        for bad in [dict(data,reserved_units=10_000_001),dict(data,jobs=[row,row]),
                    dict(data,jobs=[dict(row,body="private")]),dict(data,jobs=[dict(row,url="javascript:123")])]:
            self.assertRaises(ValueError,check_week,bad)

// Exercise the same browser-only scorer that ships in the comparison page.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {runInNewContext} from 'node:vm';
const source=readFileSync(new URL('../src/techstack/templates/_skill_score.html',import.meta.url),'utf8');
const score=runInNewContext(source+'\nskillPlan');
const jobs=[
  {required:[]}, {required:['Python']}, {required:['SQL','Python']},
  {required:['SQL']}, {required:['SQL','AWS']}, {required:['AWS']},
  {required:['Python','SQL','AWS','Spark']}, {required:['SQL','SQL']},
];
const profile=new Set(['Python']);
const result=score(jobs,profile);
assert.equal(result.total,7);
assert.equal(result.baseline.length,1);
assert.equal(result.singles[0].skills.join(),'SQL');
assert.equal(result.singles[0].gain,3);
assert.equal(result.pairs[0].gain,5);
assert.equal(new Set(result.gained(result.pairs[0])).size,5);
assert.equal(score([],profile).total,0);
assert.equal(score(jobs,new Set(['Python','SQL','AWS','Spark'])).singles.length,0);
assert.equal(score([{required:['SQL','AWS']}],profile).pairs[0].gain,1);
assert.equal(score([{required:['SQL','AWS','Spark']}],profile).closest.length,3);
assert.equal(score([{required:['SQL']},{required:['A','B','C']}],profile).pairs.length,0);
// Exhaustive reference calculation for a small vocabulary.
const tools=['Python','SQL','AWS','Spark'];
for(let m=0;m<16;m++){
  const known=new Set(tools.filter((_,i)=>m&(1<<i)));
  const r=score(jobs,known);
  const covered=extra=>jobs.filter(j=>j.required.length&&j.required.every(x=>known.has(x)||extra.includes(x)));
  const baseline=covered([]);
  assert.equal(r.baseline.length,baseline.length);
  for(const options of [r.singles,r.pairs]){
    for(const [i,option] of options.entries()){
      const newJobs=covered(option.skills).filter(job=>!baseline.includes(job));
      assert.equal(option.gain,newJobs.length);
      assert.deepEqual(new Set(r.gained(option)),new Set(newJobs));
      assert.ok(option.skills.every(s=>!known.has(s)));
      if(i)assert.ok(options[i-1].gain>=option.gain);
    }
  }
}
console.log('Skill plan scoring passed');
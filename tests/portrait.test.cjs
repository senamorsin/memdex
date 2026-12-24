const test = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const vm = require('node:vm')
const source = fs.readFileSync(require.resolve('../web/ui/portrait.js'), 'utf8')
const context = {window:{}}
vm.runInNewContext(source, context)
const compute = context.humorPortrait

test('portrait labels cover the full scale and keep missing values explicit', () => {
 const {traits, rows} = require('../web/ui/humor256.json')
 assert.equal(traits.length, 12)
 assert.equal(Object.keys(rows).length, 256)
 for (const row of Object.values(rows)) {
  assert.equal(row.length, 12)
  assert.ok(row.every(v => [null,0,0.25,0.5,0.75,1].includes(v)))
 }
})

test('only strongest action counts, with per-trait denominators', () => {
 const data = {traits:['a','b','c'], rows:{first:[1, null, null], second:[0,0.25,null]}}
 const profile = compute(data, [[5,['first']], [1,['second','unknown']], [0.25,['first','first']]])
 assert.equal(profile.count, 2)
 assert.deepEqual([...profile.scores], [5/6,0.25,null])
 assert.deepEqual([...compute(data, []).scores], [null,null,null])
})

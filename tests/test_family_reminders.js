const assert = require("node:assert/strict");
const {test} = require("node:test");
const {dueKeys} = require("../app/static/js/family_reminders.js");
const slot = (suffix,due) => ({key:suffix.repeat(32)+":2026-01-31",due});
test("only recently due unseen occurrences",() => {
    const ready=slot("a",1000), future=slot("b",1001), old=slot("c",879), boundary=slot("d",880);
    assert.deepEqual(dueKeys([ready,future,old,boundary],1000,new Set()),[ready.key,boundary.key]);
    assert.deepEqual(dueKeys([ready],1000,new Set([ready.key])),[]);
});
test("duplicates and invalid data ignored",() => {
    const ready=slot("f",1000);
    assert.deepEqual(dueKeys([ready,ready,null,{key:"phone number",due:1000},slot("e",NaN)],1000,new Set()),[ready.key]);
    assert.deepEqual(dueKeys(null,1000,new Set()),[]);
});

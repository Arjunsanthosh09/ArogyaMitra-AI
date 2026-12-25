"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const {attachAnalysisForm} = require("../app/static/js/prescription_analysis.js");

test("consent validity, duplicate submit prevention, and back-navigation reset", () => {
    const button = {disabled:false}, message = {hidden:true};
    let handler, prevented=0, reports=0, valid=false;
    const form = {
        querySelector: selector => selector.startsWith("button") ? button : message,
        checkValidity: () => valid,
        reportValidity: () => reports++,
        addEventListener: (type, fn) => { assert.equal(type,"submit");handler=fn; }
    };
    const reset=attachAnalysisForm(form);
    const event={preventDefault:()=>prevented++};
    handler(event);
    assert.equal(prevented,1);
    assert.equal(reports,1);
    assert.equal(button.disabled,false);
    valid=true;
    handler(event);
    assert.equal(button.disabled,true);
    assert.equal(message.hidden,false);
    handler(event);
    assert.equal(prevented,2);
    reset();
    assert.equal(button.disabled,false);
    assert.equal(message.hidden,true);
});

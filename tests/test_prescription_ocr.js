"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const {attachOCRForm} = require("../app/static/js/prescription_ocr.js");
test("extract button prevents duplicate submissions and resets on page restoration", () => {
    const button = {disabled:false}, message = {hidden:true};
    let handler, prevented=0;
    const form = {
        querySelector: selector => selector.startsWith("button") ? button : message,
        addEventListener: (type, fn) => { assert.equal(type,"submit");handler=fn; }
    };
    const reset=attachOCRForm(form);
    const event={preventDefault:()=>prevented++};
    handler(event);
    assert.equal(button.disabled,true);
    assert.equal(message.hidden,false);
    handler(event);
    assert.equal(prevented,1);
    reset();
    assert.equal(button.disabled,false);
    assert.equal(message.hidden,true);
    handler(event);
    assert.equal(prevented,1);
});

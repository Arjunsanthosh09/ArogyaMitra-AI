"use strict";
// Progressive enhancement only; server-side validation and lease are authoritative.
function attachOCRForm(form) {
    const button = form.querySelector('button[type="submit"]');
    const message = form.querySelector("[data-ocr-progress]");
    let busy = false;
    form.addEventListener("submit", event => {
        if (busy) { event.preventDefault(); return; }
        busy = true;
        if (button) button.disabled = true;
        if (message) message.hidden = false;
    });
    return () => {
        busy = false;
        if (button) button.disabled = false;
        if (message) message.hidden = true;
    };
}
if (typeof document !== "undefined") {
    const resets = [...document.querySelectorAll("[data-ocr-form]")].map(attachOCRForm);
    window.addEventListener("pageshow", () => resets.forEach(reset => reset()));
}
if (typeof module !== "undefined") module.exports = {attachOCRForm};

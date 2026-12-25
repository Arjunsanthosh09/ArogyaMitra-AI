"use strict";
// No clinical logic, network requests, caching, or transfer of source text here.
function attachAnalysisForm(form) {
    const button = form.querySelector('button[type="submit"]');
    const message = form.querySelector("[data-analysis-progress]");
    let busy = false;
    form.addEventListener("submit", event => {
        if (busy) {event.preventDefault();return;}
        if (!form.checkValidity()) {event.preventDefault();form.reportValidity();return;}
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
    const resets = [...document.querySelectorAll("[data-analysis-form]")].map(attachAnalysisForm);
    window.addEventListener("pageshow", () => resets.forEach(reset => reset()));
}
if (typeof module !== "undefined") module.exports = {attachAnalysisForm};

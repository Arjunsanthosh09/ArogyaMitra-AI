/* Client convenience only. No file contents read, rendered, or transmitted until form submission. */
(function () {
    "use strict";
    const MAX_FILE_BYTES = 5 * 1024 * 1024;
    const EXTENSIONS = new Set(["jpg", "jpeg", "png", "pdf"]);

    function inspectSelection(file, limit = MAX_FILE_BYTES) {
        if (!file) return {ok:false, message:"Select a document."};
        if (!Number.isSafeInteger(limit) || limit <= 0 || limit > MAX_FILE_BYTES) {
            return {ok:false, message:"Upload limits are unavailable."};
        }
        if (typeof file.name !== "string" || !file.name || file.name.length > 255 ||
            /[\/\\:\x00-\x1f\x7f]/.test(file.name)) {
            return {ok:false, message:"Choose an ordinary filename."};
        }
        const dot = file.name.lastIndexOf(".");
        const ext = dot >= 0 ? file.name.slice(dot+1).toLowerCase() : "";
        if (!EXTENSIONS.has(ext)) return {ok:false, message:"Choose a JPG, JPEG, PNG or PDF file."};
        if (!Number.isSafeInteger(file.size) || file.size <= 0) return {ok:false, message:"The selected file is empty or unavailable."};
        if (file.size > limit) return {ok:false, message:"The selected file exceeds the upload limit."};
        return {ok:true, message:"Ready to submit. The server will validate the actual document."};
    }

    function formatSize(size) {
        if (!Number.isSafeInteger(size) || size < 0) return "";
        return size < 1024*1024 ? (size/1024).toFixed(1)+" KiB" : (size/(1024*1024)).toFixed(2)+" MiB";
    }

    function init(doc, win) {
        const form = doc.getElementById("rx-upload-form");
        if (!form) return;
        const input = doc.getElementById("rx-file");
        const status = doc.getElementById("rx-file-status");
        const summary = doc.getElementById("rx-file-summary");
        const name = doc.getElementById("rx-file-name"), size = doc.getElementById("rx-file-size");
        const clear = doc.getElementById("rx-clear-file"), submit = doc.getElementById("rx-submit");
        const limit = Number(input.dataset.maxSize);
        const baseline = status.textContent;
        let submitting = false;
        function refresh() {
            const files = input.files || [];
            const file = files.length === 1 ? files[0] : null;
            const verdict = inspectSelection(file,limit);
            summary.hidden = !file;
            name.textContent = file ? file.name : "";
            size.textContent = file ? formatSize(file.size) : "";
            input.setCustomValidity(verdict.ok || !file ? "" : verdict.message);
            status.textContent = file ? verdict.message : baseline;
            submit.disabled = submitting || !verdict.ok;
            return verdict.ok;
        }
        input.addEventListener("change",refresh);
        clear.addEventListener("click", () => {
            input.value = "";
            refresh();
            input.focus();
        });
        form.addEventListener("submit", ev => {
            if (submitting || !refresh()) {
                ev.preventDefault();
                return;
            }
            submitting = true;
            submit.disabled = true;
            status.textContent = "Uploading and validating…";
            // Browser performs the regular multipart form POST. No fetch or background request.
        });
        win.addEventListener("pageshow", () => {submitting=false;refresh();});
        refresh();
    }

    if (typeof module === "object" && module.exports) module.exports={inspectSelection,formatSize,init,MAX_FILE_BYTES};
    if (typeof document !== "undefined" && typeof window !== "undefined") {
        if (document.readyState === "loading") document.addEventListener("DOMContentLoaded",()=>init(document,window),{once:true});
        else init(document,window);
    }
})();

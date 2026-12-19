/* Optional, best-effort notifications on the open Today's dashboard only.
   No clinical information, account names, background worker or external network. */
(function () {
    "use strict";
    function dueKeys(slots, nowSeconds, seen) {
        if (!Array.isArray(slots) || !Number.isFinite(nowSeconds)) return [];
        const unique = new Set();
        for (const slot of slots) {
            if (!slot || typeof slot.key !== "string" || !/^[0-9a-f]{32}:[0-9]{4}-[0-9]{2}-[0-9]{2}$/.test(slot.key) ||
                !Number.isSafeInteger(slot.due)) continue;
            if (slot.due <= nowSeconds && slot.due >= nowSeconds - 120 && !seen.has(slot.key)) unique.add(slot.key);
        }
        return Array.from(unique);
    }
    if (typeof module !== "undefined" && module.exports) {
        module.exports = {dueKeys};
        return;
    }
    if (typeof document === "undefined") return;
    function init() {
        const data = document.getElementById("fr-notification-data");
        const button = document.getElementById("fr-notify");
        const status = document.getElementById("fr-notify-status");
        if (!data || !button || !status) return;
        let slots;
        const expires = Number(data.dataset.expires);
        function expired() {
            return !Number.isFinite(expires) || Math.floor(Date.now()/1000) >= expires;
        }
        try { slots = JSON.parse(data.textContent); } catch (_) { return; }
        // Update the on-page indicators as displayed occurrences become due.
        // The server still validates every completion and the snapshot needs refreshing after edits.
        function updateToday() {
            if (expired()) {
                status.textContent = "This daily view has expired. Refresh for today's reminders.";
                return;
            }
            const now = Math.floor(Date.now() / 1000);
            const pending = document.querySelector('[data-fr-stat="pending"]');
            const overdue = document.querySelector('[data-fr-stat="overdue"]');
            if (pending && overdue && Array.isArray(slots)) {
                const valid = slots.filter(slot => slot && Number.isSafeInteger(slot.due));
                pending.textContent = String(valid.filter(slot => slot.due > now).length);
                overdue.textContent = String(valid.filter(slot => slot.due <= now).length);
            }
            for (const row of document.querySelectorAll("[data-fr-pending]")) {
                if (Number(row.dataset.frPending) <= now) {
                    const badge = row.querySelector(".fr-status");
                    if (badge) {
                        badge.textContent = "Overdue";
                        badge.classList.remove("fr-pending");
                        badge.classList.add("fr-overdue");
                    }
                    const mark = row.querySelector("[data-fr-wait]");
                    if (mark) mark.disabled = false;
                    row.removeAttribute("data-fr-pending");
                }
            }
        }
        updateToday();
        const displayTimer = window.setInterval(updateToday, 15000);
        window.addEventListener("pagehide", () => window.clearInterval(displayTimer));
        if (!("Notification" in window) || !window.isSecureContext) {
            status.textContent = "Browser alerts are unavailable here. Use the on-page reminder list.";
            return;
        }
        button.hidden = false;
        const seen = new Set();
        let timer = null;
        // No saved health data or persistent opt-in; explicit enable each page load.
        function stop() {
            if (timer !== null) window.clearInterval(timer);
            timer = null;
            button.textContent = "Enable browser alerts";
        }
        function check() {
            if (expired()) {
                stop();
                status.textContent = "This daily view has expired. Refresh for today's reminders.";
                return;
            }
            if (Notification.permission !== "granted") {
                stop();
                status.textContent = "Browser notification permission is unavailable.";
                return;
            }
            const keys = dueKeys(slots, Math.floor(Date.now() / 1000), seen);
            if (!keys.length) return;
            for (const key of keys) seen.add(key);
            try {
                const note = new Notification("ArogyaMitra AI", {
                    body: "A scheduled reminder is due. Open your private reminder dashboard.",
                    tag: "arogyamitra-family-reminder"
                });
                note.onclick = () => { window.focus(); note.close(); };
            } catch (_) {
                status.textContent = "Browser alerts could not be shown. Check your on-page reminders.";
            }
        }
        button.addEventListener("click", async () => {
            if (timer !== null) {
                stop();
                status.textContent = "Browser alerts disabled for this page.";
                return;
            }
            if (expired()) {
                status.textContent = "Refresh for today's reminders before enabling alerts.";
                return;
            }
            try {
                const permission = Notification.permission === "granted" ? "granted" :
                    await Notification.requestPermission();
                if (permission !== "granted") {
                    status.textContent = "Notifications were not allowed. The dashboard still lists reminders.";
                    return;
                }
                if (timer !== null) return;
                button.textContent = "Disable browser alerts";
                status.textContent = "Alerts enabled while this page is open. Reload after changes elsewhere; alerts must be enabled again. Recently due reminders only.";
                timer = window.setInterval(check, 15000);
                check();
            } catch (_) {
                stop();
                status.textContent = "Notifications unavailable. The dashboard still lists reminders.";
            }
        });
        document.addEventListener("visibilitychange", () => { if (!document.hidden) { updateToday(); if (timer !== null) check(); } });
        window.addEventListener("pagehide", stop);
    }
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init, {once:true});
    else init();
})();

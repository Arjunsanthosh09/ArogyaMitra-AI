/* Location and message preparation stay in the browser; no fetch, storage or dispatch. */
(function () {
    "use strict";
    const MAX_AGE_MS = 5 * 60 * 1000;
    const PRACTICE = "PRACTICE MESSAGE — no assistance requested. This is a test of the ArogyaMitra sharing workflow.";

    function normalizeLocation(coords, capturedAt) {
        if (!coords || typeof capturedAt !== "number" || !Number.isFinite(capturedAt)) return null;
        const {latitude, longitude, accuracy} = coords;
        if (![latitude, longitude, accuracy].every(Number.isFinite) ||
            Math.abs(latitude) > 90 || Math.abs(longitude) > 180 || accuracy < 0) return null;
        return {lat: Number(latitude.toFixed(4)), lon: Number(longitude.toFixed(4)),
            accuracy: Math.ceil(accuracy), at: capturedAt};
    }

    function fresh(location, now) {
        return !!location && [location.lat, location.lon, location.accuracy, location.at, now].every(Number.isFinite) &&
            Math.abs(location.lat) <= 90 && Math.abs(location.lon) <= 180 && location.accuracy >= 0 &&
            now >= location.at && now - location.at < MAX_AGE_MS;
    }

    function mapUrl(location, now) {
        if (!fresh(location, now)) return null;
        const lat = location.lat.toFixed(4), lon = location.lon.toFixed(4);
        return "https://www.openstreetmap.org/?mlat=" + lat + "&mlon=" + lon + "#map=16/" + lat + "/" + lon;
    }

    function buildMessage({mode, family = false, includeLocation = false, location = null, now = Date.now()}) {
        if (mode === "practice") return PRACTICE;
        if (mode !== "help") throw new Error("Unsupported message mode");
        let msg = family
            ? "I am helping someone who may need urgent assistance. Please contact me to confirm the situation and help if you can."
            : "I need assistance. Please contact me to confirm my situation and help if you can.";
        if (includeLocation && fresh(location, now)) {
            msg += "\nMy device's approximate location: " + location.lat.toFixed(4) + ", " +
                location.lon.toFixed(4) + " (reported accuracy about " + location.accuracy +
                " m). This may not be the patient's location.\n" + mapUrl(location, now);
        }
        return msg;
    }

    function init(doc, win) {
        const root = doc.getElementById("emergency-sos");
        const panel = root && root.querySelector(".es-message");
        if (!panel) return;
        const el = id => doc.getElementById("es-" + id);
        const modeInputs = Array.from(panel.querySelectorAll('input[name="es-mode"]'));
        const consent = el("location-consent"), locate = el("locate"), clear = el("clear");
        const locationStatus = el("location-status"), result = el("location-result");
        const include = el("include-location"), map = el("open-map");
        const shareConsent = el("share-consent"), copy = el("copy"), share = el("share");
        const preview = el("preview"), note = el("mode-note"), shareStatus = el("share-status");
        const nav = win.navigator;
        let location = null, timer = null, generation = 0, pending = false;
        const mode = () => modeInputs.find(r => r.checked)?.value || "practice";
        const ready = () => mode() === "help" && win.isSecureContext === true && !!nav.geolocation;
        const say = text => { shareStatus.textContent = text; };
        function clearLocation(message) {
            generation += 1;
            pending = false;
            if (timer !== null) win.clearTimeout(timer);
            timer = null; location = null;
            include.checked = false; result.hidden = true;
            el("coordinate").textContent = ""; el("accuracy").textContent = "";
            map.removeAttribute("href"); map.hidden = true;
            shareConsent.checked = false;
            locationStatus.textContent = message;
            render();
        }
        function render() {
            const liveLocation = fresh(location, Date.now());
            if (location && !liveLocation) {
                clearLocation("Location expired. Request it again if needed.");
                return;
            }
            consent.disabled = !ready() || pending;
            locate.disabled = !ready() || !consent.checked || pending;
            clear.disabled = !pending && !location;
            include.disabled = !liveLocation || mode() !== "help";
            result.hidden = !liveLocation;
            if (liveLocation) {
                el("coordinate").textContent = location.lat.toFixed(4) + ", " + location.lon.toFixed(4);
                el("accuracy").textContent = "about " + location.accuracy + " m";
                // Explicit map click goes to the map provider; no image/iframe/tile is loaded here.
                map.href = mapUrl(location, Date.now());
                map.hidden = false;
            }
            preview.value = buildMessage({mode: mode(), family: panel.dataset.family === "yes",
                includeLocation: include.checked, location, now: Date.now()});
            shareConsent.disabled = false;
            copy.disabled = !shareConsent.checked;
            share.disabled = !shareConsent.checked || typeof nav.share !== "function";
        }

        modeInputs.forEach(r => r.addEventListener("change", () => {
            consent.checked = false;
            note.textContent = mode() === "help"
                ? "Use only for a real need. The message contains no saved profile details. If there is an emergency, call emergency services directly."
                : "Practice messages contain no real location or medical information. Do not send them to emergency services.";
            say("Review the new message before copying or sharing.");
            clearLocation(mode() === "practice" ? "Select real assistance mode to enable location sharing."
                : ready() ? "Location not requested." : "Location requires a supported browser and HTTPS or localhost.");
        }));
        consent.addEventListener("change", () => {
            if (!consent.checked) clearLocation("Location permission withdrawn for this page.");
            render();
        });
        locate.addEventListener("click", () => {
            if (!ready() || !consent.checked || pending) return;
            clearLocation("Requesting device location…");
            // One explicit request; no watchPosition or background tracking.
            const requestId = ++generation;
            pending = true; render();
            const fail = message => {
                if (requestId !== generation) return;
                consent.checked = false;
                clearLocation(message);
            };
            try {
                nav.geolocation.getCurrentPosition(pos => {
                    if (requestId !== generation || mode() !== "help" || !consent.checked) return;
                    const next = normalizeLocation(pos.coords, pos.timestamp);
                    if (!fresh(next, Date.now())) {
                        fail("Location could not be verified as recent. Try again.");
                        return;
                    }
                    pending = false; consent.checked = false; location = next;
                    shareConsent.checked = false;
                    locationStatus.textContent = "Location captured on this device only.";
                    timer = win.setTimeout(() => clearLocation("Location expired. Request it again if needed."),
                        MAX_AGE_MS - (Date.now() - location.at));
                    render();
                }, err => fail(err && err.code === 1 ? "Location access denied. You can continue without location."
                    : "Location is unavailable or timed out. You can continue without location."),
                {enableHighAccuracy: false, maximumAge: 0, timeout: 12000});
            } catch (_) { fail("Location access unavailable. You can continue without location."); }
        });
        clear.addEventListener("click", () => {
            consent.checked = false;
            clearLocation("Location removed from this page.");
            say("Review the new message before sharing.");
        });
        include.addEventListener("change", () => {
            shareConsent.checked = false;
            render();
            say("Message updated. Review its location details before sharing.");
        });
        map.addEventListener("click", e => {
            if (mode() !== "help" || !fresh(location, Date.now())) {
                e.preventDefault();
                clearLocation("Location expired. Request it again if needed.");
            }
        });
        shareConsent.addEventListener("change", render);
        function approvedText() {
            render();
            // render can revoke consent if a location has just expired.
            return shareConsent.checked ? preview.value : null;
        }
        copy.addEventListener("click", async () => {
            const message = approvedText();
            if (message === null) return;
            try {
                if (!nav.clipboard || typeof nav.clipboard.writeText !== "function") throw Error();
                await nav.clipboard.writeText(message);
                say("Copied to your clipboard. Paste into your chosen messaging app and verify the recipient. Nothing has been sent.");
            } catch (_) {
                preview.focus(); preview.select();
                say("Clipboard access unavailable. Copy the selected text manually, then paste into your chosen messaging app.");
            }
        });
        share.addEventListener("click", async () => {
            const message = approvedText();
            if (message === null || typeof nav.share !== "function") return;
            try {
                await nav.share({text: message});
                say("Share menu completed. ArogyaMitra cannot confirm a recipient, message delivery or response.");
            } catch (_) {
                say("Share cancelled or unavailable. No delivery is confirmed. You can use Copy instead.");
            }
        });
        win.addEventListener("pagehide", () => {
            consent.checked = false;
            clearLocation("Location cleared when leaving this page.");
            shareConsent.checked = false;
            render();
        });
        // BFCache restores must not restore a previous location or permission.
        win.addEventListener("pageshow", ev => {
            if (ev.persisted) {
                consent.checked = false;
                clearLocation("Location cleared. Request it again if needed.");
            }
        });
        render();
        if (typeof nav.share !== "function") say("Device share menu is unavailable. Copy the message and paste into SMS or WhatsApp.");
    }

    if (typeof module === "object" && module.exports) {
        module.exports = {normalizeLocation, fresh, mapUrl, buildMessage, MAX_AGE_MS, init};
    }
    if (typeof document !== "undefined" && typeof window !== "undefined") {
        if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", () => init(document, window), {once: true});
        else init(document, window);
    }
})();

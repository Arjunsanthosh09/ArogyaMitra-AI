/* Browser-only location + Haversine calculations. No fetch, storage, geocoding
 * providers, or URL location parameters. CommonJS export is only for Node tests.
 */
(function () {
    "use strict";
    const EARTH_KM = 6371.0088;
    const RADII = new Set([5, 10, 25, 50, 100]);
    const RADIANS = Math.PI / 180;
    function validPosition(lat, lon) {
        return typeof lat === "number" && typeof lon === "number" &&
            Number.isFinite(lat) && Number.isFinite(lon) &&
            Math.abs(lat) <= 90 && Math.abs(lon) <= 180;
    }
    function haversine(lat1, lon1, lat2, lon2) {
        if (!validPosition(lat1, lon1) || !validPosition(lat2, lon2)) {
            throw new RangeError("Invalid location");
        }
        const dLat = (lat2 - lat1) * RADIANS;
        const dLon = (lon2 - lon1) * RADIANS;
        const a = Math.sin(dLat / 2) ** 2 +
            Math.cos(lat1 * RADIANS) * Math.cos(lat2 * RADIANS) *
            Math.sin(dLon / 2) ** 2;
        return 2 * EARTH_KM * Math.asin(Math.sqrt(Math.max(0, Math.min(1, a))));
    }
    function rankFacilities(origin, facilities, filters) {
        if (!origin || !validPosition(origin.lat, origin.lon) || !RADII.has(filters.radius)) {
            throw new RangeError("Invalid search origin or radius");
        }
        return facilities.filter(row => row && validPosition(row.lat, row.lon) &&
                (!filters.district || row.district === filters.district) &&
                (!filters.type || row.type === filters.type) &&
                (!filters.ownership || row.ownership === filters.ownership))
            .map(row => ({ row, distance: haversine(origin.lat, origin.lon, row.lat, row.lon) }))
            .filter(item => item.distance <= filters.radius)
            .sort((a, b) => a.distance - b.distance ||
                String(a.row.key).localeCompare(String(b.row.key)));
    }
    // Explicitly invented demonstration points, no real facility references or contacts.
    const demoOrigin = { lat: 9.5, lon: 76.5 };
    const demoFacilities = [
        { key: "demo-a", name: "Fictional clinic A", lat: 9.51, lon: 76.51,
          district: "Kottayam", ownership: "private", ownership_label: "Private (fictional)",
          type: "private_hospital", type_label: "Fictional hospital" },
        { key: "demo-b", name: "Fictional health centre B", lat: 9.54, lon: 76.51,
          district: "Kottayam", ownership: "government", ownership_label: "Government (fictional)",
          type: "community_health_centre", type_label: "Fictional health centre" },
        { key: "demo-c", name: "Fictional hospital C", lat: 9.65, lon: 76.56,
          district: "Kottayam", ownership: "government", ownership_label: "Government (fictional)",
          type: "general_hospital", type_label: "Fictional hospital" },
    ];
    if (typeof module !== "undefined" && module.exports) {
        module.exports = { validPosition, haversine, rankFacilities, demoOrigin, demoFacilities };
    }
    if (typeof document === "undefined") return;
    const app = document.getElementById("nearby-app");
    if (!app) return;
    const academicDemo = app.dataset.academicDemo === "true";
    const el = id => document.getElementById(id);
    const locationButton = el("nearby-location");
    const clearButton = el("nearby-clear");
    const demoButton = el("nearby-demo");
    const status = el("nearby-status");
    const results = el("nearby-results");
    const title = el("nearby-result-title");
    const detail = el("nearby-result-detail");
    const more = el("nearby-more");
    const controls = ["nearby-radius","nearby-district","nearby-type","nearby-ownership"].map(el);
    let payload;
    try {
        payload = JSON.parse(el("nearby-data").textContent);
        if (!Array.isArray(payload)) throw new Error("Invalid payload");
        payload = payload.filter(row => row && typeof row.key === "string" &&
            typeof row.name === "string" && validPosition(row.lat, row.lon) &&
            (academicDemo ? row.academic_demo === true : row.academic_demo !== true));
    } catch (_) {
        payload = [];
        locationButton.disabled = true;
        status.textContent = "Facility coordinate data could not be loaded.";
    }
    let origin = null, mode = null, accuracy = null, visible = 12, generation = 0, waiting = false;
    const initialDisabled = locationButton.disabled || payload.length === 0;
    function node(tag, className, text) {
        const item = document.createElement(tag);
        if (className) item.className = className;
        if (text !== undefined) item.textContent = String(text);
        return item;
    }
    function allowLink(value) {
        // Independent client-side allowlist; links never contain device origin.
        if (typeof value !== "string" || /[\\\s]/.test(value)) return null;
        try {
            const url = new URL(value);
            if (url.protocol !== "https:" || url.username || url.password || url.port || url.hash) return null;
            const host = url.hostname;
            if (["www.openstreetmap.org","openstreetmap.org"].includes(host)) {
                return !url.search && /^\/(node|way|relation)\/[1-9][0-9]{0,14}$/.test(url.pathname) ? url.href : null;
            }
            if (host === "sha.kerala.gov.in") return url.pathname === "/" && /^\?page_id=[1-9][0-9]{0,9}$/.test(url.search) ? url.href : null;
            return ["dhs.kerala.gov.in","dme.kerala.gov.in","kerala.gov.in","www.kerala.gov.in"].includes(host) && !url.search ? url.href : null;
        } catch (_) { return null; }
    }
    function link(container, href, label) {
        const safe = allowLink(href);
        if (!safe) return;
        const a = node("a", "hd-source", label);
        a.href = safe;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        container.append(a);
    }
    function card(item, isDemo, isAcademic) {
        const row = item.row;
        const article = node("article", "hd-card" + ((isDemo || isAcademic) ? " nearby-demo-card" : ""));
        article.append(node("span","hd-type",row.type_label + " · " + row.ownership_label),
                       node("h3","",row.name));
        const distance = node("p","nearby-distance",item.distance.toFixed(1) + " km");
        distance.append(node("small","","Approximate straight-line distance"));
        article.append(distance);
        if (isDemo) {
            article.append(node("p","nearby-warning","Invented facility for demonstration only. No directions or contacts."));
            return article;
        }
        if (isAcademic) {
            article.append(node("p", "hd-address", [row.locality, row.district + " district, Kerala"].filter(Boolean).join(" · ")),
                node("p", "nearby-warning", "Auto-enabled for academic demo. Source location unverified. Do not use for travel, navigation or medical care."));
            return article;
        }
        article.append(node("p","hd-address", [row.address || "Full address not listed", row.locality,
            row.district + " district, Kerala", row.pincode].filter(Boolean).join(" · ")),
            node("small","hd-provenance","Location review date: " + row.review_date + " · Service availability unverified"));
        const actions = node("div","hd-actions");
        for (const phone of new Set([row.phone,row.alternate])) {
            if (typeof phone==="string" && /^\+91[1-9][0-9]{9}$/.test(phone)) {
                const a = node("a","hd-call",phone);
                a.href="tel:"+phone;
                actions.append(a);
            }
        }
        link(actions,row.source_url,"Directory source");
        link(actions,row.review_source_url,"Location review source");
        article.append(actions);
        return article;
    }
    function resetOrigin() {
        generation++;
        origin = null; mode = null; accuracy = null; waiting = false; visible = 12;
        locationButton.disabled = initialDisabled;
        demoButton.disabled = false;
        clearButton.disabled = true;
        results.replaceChildren();
        more.hidden = true;
        title.textContent = "Distance results";
        detail.textContent = "Choose your location or the fictional demo.";
    }
    function render(reset) {
        if (reset) visible = 12;
        if (!origin || !mode) return;
        const isDemo = mode === "demo";
        const isAcademic = !isDemo && academicDemo;
        const filters = { radius:Number(controls[0].value), district:controls[1].value,
            type:controls[2].value, ownership:controls[3].value };
        if (!isDemo && accuracy > filters.radius*1000) {
            results.replaceChildren();
            title.textContent="Location accuracy is wider than the search radius";
            detail.textContent="Choose a larger radius or request your location again. Distance ordering would be unreliable for the selected radius.";
            more.hidden=true;
            return;
        }
        let items;
        try { items = rankFacilities(origin, isDemo ? demoFacilities : payload, filters); }
        catch (_) { status.textContent="Invalid location or search filter."; resetOrigin(); return; }
        title.textContent = isDemo ? "Fictional demo results (" + items.length + ")" :
            items.length + (isAcademic ? " unverified demo listings within " : " reviewed-location facilities within ") + filters.radius + " km";
        detail.textContent = isDemo ? "Synthetic origin and facilities, not a real hospital search." :
            isAcademic ? "Academic distance calculation only. Source locations are not verified." :
            "Sorted by approximate straight-line distance. Unreviewed and expired locations are excluded.";
        results.replaceChildren();
        if (!items.length) {
            const empty = node("div","hd-empty");
            empty.append(node("h3","","No matching facilities in this radius"),
                         node("p","","Try a wider radius or fewer filters. This does not mean no facilities exist nearby."));
            results.append(empty);
        } else {
            for (const item of items.slice(0,visible)) results.append(card(item,isDemo,isAcademic));
        }
        more.hidden = visible >= items.length;
    }
    locationButton.addEventListener("click", function () {
        if (initialDisabled || waiting) return;
        resetOrigin();
        if (!window.isSecureContext || !navigator.geolocation) {
            status.textContent="Device location requires HTTPS or a trusted localhost page and a supporting browser. Browse by district instead.";
            return;
        }
        waiting = true;
        const requestId = ++generation;
        locationButton.disabled = true;
        clearButton.disabled = false;
        status.textContent = "Waiting for your location permission…";
        try { navigator.geolocation.getCurrentPosition(function (position) {
            if (generation !== requestId) return;
            waiting = false;
            const {latitude,longitude,accuracy: acc} = position.coords;
            if (!validPosition(latitude,longitude) || !Number.isFinite(acc) || acc < 0 || acc > 20000) {
                resetOrigin();
                status.textContent="Location unavailable or too imprecise for distance ordering. Try again or browse by district.";
                return;
            }
            origin = {lat:latitude,lon:longitude};
            accuracy = acc;
            mode = "real";
            locationButton.disabled = initialDisabled;
            clearButton.disabled = false;
            status.textContent = "Device location received (reported accuracy approximately " +
                Math.max(1,Math.round(accuracy)) + " m). It remains in this browser; clear when finished.";
            render(true);
        }, function (error) {
            if (generation !== requestId) return;
            resetOrigin();
            status.textContent = error.code === 1 ? "Location permission was denied. Browse by district instead." :
                "Location could not be obtained. Try again or browse by district.";
        }, {enableHighAccuracy:false,timeout:12000,maximumAge:0});
        } catch (_) { resetOrigin();status.textContent="Location could not be requested. Browse by district instead."; }
    });
    demoButton.addEventListener("click",function () {
        resetOrigin();
        controls[0].value="25";
        controls.slice(1).forEach(control => { control.value=""; });
        origin={...demoOrigin}; mode="demo"; clearButton.disabled=false;
        status.textContent="Fictional demonstration active. No real location requested; no hospitals recommended.";
        render(true);
    });
    clearButton.addEventListener("click",function () {
        resetOrigin();
        status.textContent="Location cleared. No device coordinates retained by this page.";
    });
    for (const control of controls) control.addEventListener("change",() => render(true));
    more.addEventListener("click",function () {visible+=12;render(false);});
    window.addEventListener("pagehide",function () { resetOrigin(); status.textContent="No location requested."; });
})();

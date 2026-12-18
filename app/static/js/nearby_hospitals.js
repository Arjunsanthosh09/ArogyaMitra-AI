/* Browser-only distances and optional Leaflet map tiles after explicit opt-in.
 * No persistence, geocoding, or location submission to Flask.
 * CommonJS export is only for Node tests.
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
    function createLocationWatcher(geo, onPosition, onError, now = Date.now) {
        let id = null, active = false, token = 0, last = -Infinity;
        const supported = !!(geo && typeof geo.watchPosition === "function" &&
            typeof geo.clearWatch === "function");
        function stop() {
            token++;
            active = false;
            if (id !== null) {
                try { geo.clearWatch(id); } catch (_) {}
                id = null;
            }
        }
        function start() {
            if (!supported || active) return false;
            active = true;
            const request = ++token;
            last = -Infinity;
            try {
                const newId = geo.watchPosition(position => {
                    if (!active || token !== request || now() - last < 10000) return;
                    last = now();
                    onPosition(position);
                }, error => {
                    if (!active || token !== request) return;
                    stop();
                    onError(error);
                }, {enableHighAccuracy:false,timeout:20000,maximumAge:5000});
                // Handle a provider that invokes a callback synchronously.
                if (active && request === token) id = newId;
                else geo.clearWatch(newId);
                return active;
            } catch (_) {
                stop();
                onError(null);
                return false;
            }
        }
        return {start,stop,supported,isActive:()=>active};
    }
    function createNearbyMap(L, ui, makeNode, onSelect = () => {}) {
        let map = null, overlays = null, tiles = null, searchBounds = null;
        let selected = null, expanded = false;
        const pins = new Map();
        const ready = !!(ui.panel && ui.canvas && ui.toggle && ui.status &&
            ui.count && ui.dot && ui.label);
        const available = !!(L && typeof L.map === "function");
        const doc = ui.doc;
        function showMessage(message) {
            if (ready) ui.status.textContent = message;
        }
        function setControls(enabled) {
            if (!ready) return;
            for (const button of [ui.toggle,ui.recenter,ui.expand]) {
                if (button) button.disabled = !enabled;
            }
        }
        function resize() {
            if (map) map.invalidateSize({pan:false});
        }
        function expandState(value) {
            expanded = value;
            if (ui.expand) {
                ui.expand.textContent = value ? "Exit full screen" : "Full screen";
                if (ui.expand.setAttribute) ui.expand.setAttribute("aria-pressed",String(value));
            }
            resize();
        }
        function collapse() {
            if (!ready) return;
            if (ui.panel.classList) ui.panel.classList.remove("nearby-map-expanded");
            if (doc && doc.fullscreenElement === ui.panel && doc.exitFullscreen) {
                Promise.resolve(doc.exitFullscreen()).catch(()=>{});
            }
            expandState(false);
        }
        function toggleExpand() {
            if (!map) return;
            if (expanded || (doc && doc.fullscreenElement === ui.panel)) {
                collapse();
                return;
            }
            if (ui.panel.requestFullscreen) {
                Promise.resolve(ui.panel.requestFullscreen()).then(()=>{
                    if (map) expandState(true);
                    else collapse();
                }).catch(()=>{
                    if (map && ui.panel.classList) {
                        ui.panel.classList.add("nearby-map-expanded");
                        expandState(true);
                    }
                });
            } else if (ui.panel.classList) {
                ui.panel.classList.add("nearby-map-expanded");
                expandState(true);
            }
        }
        function stopTiles() {
            if (map && tiles) map.removeLayer(tiles);
            tiles = null;
            if (ready) ui.toggle.textContent = "Load street map (online)";
        }
        function openTiles() {
            if (!map || tiles) return;
            try {
                // Only load tiles for the visible viewport, after an explicit user action.
                const candidate = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
                    attribution:'&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener noreferrer">OpenStreetMap contributors</a>',
                    maxZoom:19, referrerPolicy:"strict-origin-when-cross-origin",
                    updateWhenIdle:true, updateWhenZooming:false
                });
                tiles = candidate;
                candidate.on("tileerror", () => {
                    if (tiles === candidate) showMessage("Street imagery is temporarily unavailable. Markers and distance results still work.");
                });
                candidate.addTo(map);
                ui.toggle.textContent = "Hide street map";
                showMessage("Street map active. Distances are straight-line estimates.");
            } catch (_) {
                stopTiles();
                showMessage("Street imagery unavailable. Markers and distance results still work.");
            }
        }
        function clear() {
            if (!ready) return;
            collapse();
            stopTiles();
            if (map) {
                map.remove();
                map = null;
            }
            pins.clear();
            overlays = null;
            searchBounds = null;
            selected = null;
            setControls(false);
            ui.panel.hidden = true;
            showMessage("");
        }
        function popup(title, description, note) {
            const wrapper = makeNode("div","map-popup");
            wrapper.append(makeNode("strong","",title),makeNode("p","",description),makeNode("p","",note));
            return wrapper;
        }
        function recenter() {
            if (!map || !searchBounds) return;
            map.invalidateSize({pan:false});
            map.fitBounds(searchBounds,{padding:[28,28],maxZoom:16,animate:false});
        }
        function focus(key) {
            if (!map || !pins.has(String(key))) return false;
            selected = String(key);
            const pin = pins.get(selected);
            map.setView(pin.getLatLng(),Math.max(13,map.getZoom()),{animate:false});
            pin.openPopup();
            onSelect(selected);
            return true;
        }
        function update(origin, items, radius, mode, options = {}) {
            if (!ready) return false;
            ui.panel.hidden = false;
            const fictional = mode === "demo";
            const academic = mode === "academic";
            const color = fictional ? "#697683" : academic ? "#a66a18" : "#16816b";
            ui.label.textContent = fictional ? "Fictional facilities" : academic ?
                "Unverified demo listings" : "Reviewed location listings";
            if (ui.dot.style) ui.dot.style.backgroundColor = color;
            ui.count.textContent = items.length + " facilities · " + radius + " km search radius";
            if (!available) {
                showMessage("Map library unavailable. Check internet access; the distance list still works.");
                setControls(false);
                return false;
            }
            try {
                const fresh = !map;
                if (fresh) {
                    map = L.map(ui.canvas,{maxZoom:18,minZoom:2,scrollWheelZoom:false});
                    map.setView([origin.lat,origin.lon],11,{animate:false});
                    overlays = L.layerGroup().addTo(map);
                    L.control.scale({imperial:false}).addTo(map);
                }
                overlays.clearLayers();
                pins.clear();
                const center = [origin.lat,origin.lon];
                const ring = L.circle(center,{radius:radius*1000,color:"#157eac",weight:2,
                    dashArray:"6 6",fillOpacity:0.06,interactive:false}).addTo(overlays);
                if (!fictional && Number.isFinite(options.accuracy) && options.accuracy > 0) {
                    L.circle(center,{radius:options.accuracy,color:"#157eac",weight:1,
                        fillOpacity:0.12,interactive:false}).addTo(overlays);
                }
                L.circleMarker(center,{radius:9,color:"#fff",weight:3,fillColor:"#157eac",fillOpacity:1})
                    .bindPopup(popup(fictional ? "Fictional search origin" : "Your location",
                        "Center of the selected search radius", "Location is approximate."))
                    .addTo(overlays);
                items.forEach((item,index) => {
                    const row = item.row;
                    const key = String(row.key);
                    const warning = fictional ? "Invented classroom facility." : academic ?
                        "Unverified source coordinates — classroom demonstration only." :
                        "Reviewed location; service availability unverified.";
                    // Icon markup is constant and contains no dataset values.
                    const icon = L.divIcon({
                        className:"nearby-hospital-pin "+(fictional?"demo":academic?"academic":"reviewed")+(index===0?" nearest":""),
                        html:'<span class="hospital-symbol" aria-hidden="true">+</span>',
                        iconSize:[30,30],iconAnchor:[15,15],popupAnchor:[0,-15]
                    });
                    const pin = L.marker([row.lat,row.lon],{icon,title:String(row.name),alt:String(row.name),
                        keyboard:true,riseOnHover:true});
                    pin.bindPopup(popup(row.name,item.distance.toFixed(1)+" km straight-line distance",warning));
                    pin.on("popupopen",()=>{
                        selected = key;
                        onSelect(key);
                    });
                    pin.addTo(overlays);
                    pins.set(key,pin);
                });
                resize();
                searchBounds = ring.getBounds();
                if (fresh || options.fit !== false) recenter();
                if (selected && !pins.has(selected)) selected = null;
                setControls(true);
                if (options.online === true) openTiles();
                else showMessage(tiles ? "Street map active. Distances are straight-line estimates." :
                    "Pins-only view. Load the street map to display roads and place names.");
                return true;
            } catch (_) {
                clear();
                ui.panel.hidden = false;
                showMessage("Map could not be initialized. Distance results are still available.");
                return false;
            }
        }
        if (ready) {
            ui.toggle.addEventListener("click",()=>{
                if (!map || ui.toggle.disabled) return;
                if (tiles) {
                    stopTiles();
                    showMessage("Street map hidden. Pins-only view active.");
                } else openTiles();
            });
            if (ui.recenter) ui.recenter.addEventListener("click",recenter);
            if (ui.expand) ui.expand.addEventListener("click",toggleExpand);
            if (doc && doc.addEventListener) {
                doc.addEventListener("fullscreenchange",()=>{
                    if (!ui.panel.classList || !ui.panel.classList.contains("nearby-map-expanded"))
                        expandState(doc.fullscreenElement===ui.panel);
                });
                doc.addEventListener("keydown",event=>{
                    if (event.key==="Escape" && expanded) collapse();
                });
            }
        }
        return {update,clear,focus,recenter};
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
        module.exports = { validPosition, haversine, rankFacilities, demoOrigin, demoFacilities, createNearbyMap, createLocationWatcher };
    }
    if (typeof document === "undefined") return;
    const app = document.getElementById("nearby-app");
    if (!app) return;
    const academicDemo = app.dataset.academicDemo === "true";
    const el = id => document.getElementById(id);
    const locationButton = el("nearby-location");
    const pinsButton = el("nearby-pins");
    const liveButton = el("nearby-live");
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
    let pendingOnline = false, lastItems = [], selectedKey = null;
    if (pinsButton) pinsButton.disabled = initialDisabled;
    function node(tag, className, text) {
        const item = document.createElement(tag);
        if (className) item.className = className;
        if (text !== undefined) item.textContent = String(text);
        return item;
    }
    const mapView = createNearbyMap(window.L,{
        panel:el("nearby-map-panel"), canvas:el("nearby-map"),
        toggle:el("nearby-map-tiles"), status:el("nearby-map-status"),
        count:el("nearby-map-count"), dot:el("nearby-map-facility-dot"),
        label:el("nearby-map-facility-label"),recenter:el("nearby-map-recenter"),
        expand:el("nearby-map-expand"),doc:document
    },node,selectCard);
    function selectCard(key) {
        const index = lastItems.findIndex(item=>String(item.row.key)===String(key));
        if (index < 0) return;
        if (selectedKey===String(key) && visible>index) return;
        selectedKey=String(key);
        if (index>=visible) visible=Math.ceil((index+1)/12)*12;
        renderCards(mode==="demo",mode!=="demo" && academicDemo);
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
        const isSelected=String(row.key)===selectedKey;
        const article = node("article", "hd-card" + ((isDemo || isAcademic) ? " nearby-demo-card" : "") +
            (isSelected ? " nearby-selected-card" : ""));
        article.append(node("span","hd-type",row.type_label + " · " + row.ownership_label),
                       node("h3","",row.name));
        const distance = node("p","nearby-distance",item.distance.toFixed(1) + " km");
        distance.append(node("small","","Approximate straight-line distance"));
        article.append(distance);
        const showPin=node("button","nearby-secondary nearby-map-select","Show on map");
        showPin.type="button";
        if (showPin.setAttribute) showPin.setAttribute("aria-pressed",String(isSelected));
        showPin.addEventListener("click",()=>{
            if (mapView.focus(row.key)) {
                const mapPanel=el("nearby-map-panel");
                if (mapPanel && mapPanel.scrollIntoView) mapPanel.scrollIntoView({block:"start"});
            } else status.textContent="Map marker unavailable. The distance list remains available.";
        });
        article.append(showPin);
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
    const watcher=createLocationWatcher(navigator.geolocation,position=>{
        const {latitude,longitude,accuracy:acc}=position.coords;
        if (mode!=="real") return;
        if (!validPosition(latitude,longitude) || !Number.isFinite(acc) || acc<0 || acc>20000) {
            status.textContent="Live position too imprecise. Showing the last usable location.";
            return;
        }
        origin={lat:latitude,lon:longitude};
        accuracy=acc;
        status.textContent="Live location active · reported accuracy approximately "+Math.max(1,Math.round(acc))+" m.";
        render(true,{fit:false});
    },()=>{
        syncLiveButton();
        status.textContent="Live location stopped because the browser could not update it. Showing the last usable location.";
    });
    function syncLiveButton() {
        if (!liveButton) return;
        liveButton.disabled=mode!=="real" || waiting || !watcher.supported;
        liveButton.textContent=watcher.isActive()?"Stop live location":"Start live location";
        if (liveButton.setAttribute) liveButton.setAttribute("aria-pressed",String(watcher.isActive()));
    }
    function resetOrigin() {
        watcher.stop();
        mapView.clear();
        generation++;
        origin = null; mode = null; accuracy = null; waiting = false; visible = 12;
        pendingOnline=false; lastItems=[]; selectedKey=null;
        if (pinsButton) pinsButton.disabled=initialDisabled;
        syncLiveButton();
        locationButton.disabled = initialDisabled;
        demoButton.disabled = false;
        clearButton.disabled = true;
        results.replaceChildren();
        more.hidden = true;
        title.textContent = "Distance results";
        detail.textContent = "Choose your location or the fictional demo.";
    }
    function render(reset,options={}) {
        if (reset) visible = 12;
        if (!origin || !mode) return;
        const isDemo = mode === "demo";
        const isAcademic = !isDemo && academicDemo;
        const filters = { radius:Number(controls[0].value), district:controls[1].value,
            type:controls[2].value, ownership:controls[3].value };
        if (!isDemo && accuracy > filters.radius*1000) {
            mapView.clear();
            lastItems=[];selectedKey=null;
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
        lastItems=items;
        if (selectedKey && !items.some(item=>String(item.row.key)===selectedKey)) selectedKey=null;
        const index=items.findIndex(item=>String(item.row.key)===selectedKey);
        if (index>=visible) visible=Math.ceil((index+1)/12)*12;
        renderCards(isDemo,isAcademic);
        if (reset) {
            const opened=mapView.update(origin,items,filters.radius,isDemo?"demo":isAcademic?"academic":"real",
                {online:pendingOnline,fit:options.fit!==false,accuracy:isDemo?null:accuracy});
            if (opened) pendingOnline=false;
        }
    }
    function renderCards(isDemo,isAcademic) {
        results.replaceChildren();
        if (!lastItems.length) {
            const empty=node("div","hd-empty");
            empty.append(node("h3","","No matching facilities in this radius"),
                node("p","","Try a wider radius or fewer filters. This does not mean no facilities exist nearby."));
            results.append(empty);
        } else {
            for (const item of lastItems.slice(0,visible)) results.append(card(item,isDemo,isAcademic));
        }
        more.hidden=visible>=lastItems.length;
    }
    function requestLocation(online) {

        if (initialDisabled || waiting) return;
        resetOrigin();
        if (!window.isSecureContext || !navigator.geolocation) {
            status.textContent="Device location requires HTTPS or a trusted localhost page and a supporting browser. Browse by district instead.";
            return;
        }
        pendingOnline=online;
        waiting = true;
        syncLiveButton();
        if (pinsButton) pinsButton.disabled=true;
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
            if (pinsButton) pinsButton.disabled=initialDisabled;
            syncLiveButton();
            clearButton.disabled = false;
            status.textContent = "Device location received (reported accuracy approximately " +
                Math.max(1,Math.round(accuracy)) + " m). Coordinates stay out of Flask and MySQL; loading online map tiles can reveal the approximate viewed area. Clear when finished.";
            render(true);
        }, function (error) {
            if (generation !== requestId) return;
            resetOrigin();
            status.textContent = error.code === 1 ? "Location permission was denied. Browse by district instead." :
                "Location could not be obtained. Try again or browse by district.";
        }, {enableHighAccuracy:false,timeout:12000,maximumAge:0});
        } catch (_) { resetOrigin();status.textContent="Location could not be requested. Browse by district instead."; }
    }
    locationButton.addEventListener("click",()=>requestLocation(true));
    if (pinsButton) pinsButton.addEventListener("click",()=>requestLocation(false));
    if (liveButton) liveButton.addEventListener("click",()=>{
        if (mode!=="real" || waiting || !watcher.supported) return;
        if (watcher.isActive()) {
            watcher.stop();
            status.textContent="Live location stopped. Showing the last usable location.";
        } else if (watcher.start()) {
            status.textContent="Live location enabled. Updates are limited to one every 10 seconds.";
        }
        syncLiveButton();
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
        status.textContent="Location cleared from the page. Previously requested online map tiles may remain in browser or provider logs.";
    });
    for (const control of controls) control.addEventListener("change",() => render(true));
    more.addEventListener("click",function () {visible+=12;render(false);});
    if (document.addEventListener) document.addEventListener("visibilitychange",()=>{
        if (document.hidden && watcher.isActive()) {
            watcher.stop();syncLiveButton();
            status.textContent="Live location stopped because the page was hidden.";
        }
    });
    window.addEventListener("pagehide",function () { resetOrigin(); status.textContent="No location requested."; });
})();

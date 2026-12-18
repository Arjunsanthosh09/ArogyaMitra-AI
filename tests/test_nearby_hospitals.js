"use strict";
const test=require("node:test");
const assert=require("node:assert/strict");
const {haversine,rankFacilities,validPosition,demoOrigin,demoFacilities}=require("../app/static/js/nearby_hospitals.js");
test("same point distance zero",()=>assert.equal(haversine(9.5,76.5,9.5,76.5),0));
test("one latitude degree approximately 111.195 km",()=>assert.ok(Math.abs(haversine(0,0,1,0)-111.195)<0.01));
test("antipodes finite",()=>assert.ok(Math.abs(haversine(0,0,0,180)-20015.114)<0.01));
test("date line crossing uses short distance",()=>assert.ok(haversine(0,179.9,0,-179.9)<23));
test("invalid coordinates fail",()=>{for(const v of [NaN,Infinity,91,"9",null]) assert.equal(validPosition(v,76),false);assert.throws(()=>haversine(91,76,9,76));});
test("demo radius sorting",()=>{const r=rankFacilities(demoOrigin,demoFacilities,{radius:25});assert.equal(r.length,3);assert.deepEqual(r.map(x=>x.row.key),["demo-a","demo-b","demo-c"]);});
test("small radius",()=>assert.equal(rankFacilities(demoOrigin,demoFacilities,{radius:5}).length,2));
test("ownership filters",()=>assert.equal(rankFacilities(demoOrigin,demoFacilities,{radius:25,ownership:"private"}).length,1));
test("district and type filters",()=>assert.equal(rankFacilities(demoOrigin,demoFacilities,{radius:25,district:"Kottayam",type:"general_hospital"}).length,1));
test("invalid radius fails",()=>assert.throws(()=>rankFacilities(demoOrigin,demoFacilities,{radius:10000})));
test("tie order stable and source unchanged",()=>{const rows=[{key:"b",lat:9,lon:76},{key:"a",lat:9,lon:76}];assert.deepEqual(rankFacilities({lat:9,lon:76},rows,{radius:5}).map(x=>x.row.key),["a","b"]);assert.equal(rows[0].key,"b");});
test("invalid facility coordinate excluded",()=>assert.equal(rankFacilities(demoOrigin,[{key:"x",lat:null,lon:76}],{radius:25}).length,0));

test("academic GPS demo uses source data and never offers contact links", () => {
    const fs = require("node:fs");
    const vm = require("node:vm");
    class Stub {
        constructor() { this.children=[]; this.listeners={}; this.dataset={}; this.value=""; this.disabled=false; }
        append(...children) { this.children.push(...children); }
        replaceChildren(...children) { this.children=children; }
        addEventListener(event, listener) { this.listeners[event]=listener; }
    }
    const elements = {};
    const get = id => elements[id] ||= new Stub();
    get("nearby-app").dataset.academicDemo="true";
    get("nearby-radius").value="25";
    get("nearby-data").textContent=JSON.stringify([{
        key:"fixture",name:"Academic facility fixture",lat:9.51,lon:76.51,
        district:"Kottayam",type:"general_hospital",type_label:"Hospital",
        ownership:"government",ownership_label:"Government",academic_demo:true,
        phone:"+919876543210",review_source_url:"https://www.openstreetmap.org/node/99"
    }]);
    const context = {
        document:{ getElementById:get, createElement:()=>new Stub() },
        window:{ isSecureContext:true, addEventListener(){} },
        navigator:{ geolocation:{ getCurrentPosition(ok) {
            ok({coords:{latitude:9.5,longitude:76.5,accuracy:20}});
        } } },
        URL,
    };
    vm.runInNewContext(fs.readFileSync(require.resolve("../app/static/js/nearby_hospitals.js"),"utf8"),context);
    get("nearby-location").listeners.click();
    assert.match(get("nearby-result-title").textContent,/1 unverified demo listings/);
    assert.equal(get("nearby-results").children.length,1);
    const card = JSON.stringify(get("nearby-results").children[0]);
    assert.match(card,/Source location unverified/);
    assert.doesNotMatch(card,/tel:|9876543210|openstreetmap|Location review date/);
});

function mapFixture() {
    const {createNearbyMap} = require("../app/static/js/nearby_hospitals.js");
    const calls = {markers:[], circles:[], tiles:[], removed:0, removedTiles:0, fits:0, initialViews:0, selections:[], focused:0, zoom:11};
    const elem = () => ({style:{},children:[],listeners:{},attributes:{},classList:new Set(),setAttribute(k,v){this.attributes[k]=v;},append(...items){this.children.push(...items);},
        addEventListener(event,handler){this.listeners[event]=handler;}});
    const ui = Object.fromEntries(["panel","canvas","toggle","status","count","dot","label","recenter","expand"].map(k=>[k,elem()]));
    const classes=new Set();
    ui.panel.classList={add:k=>classes.add(k),remove:k=>classes.delete(k),contains:k=>classes.has(k)};
    const layer = {addTo(){return this;},clearLayers(){calls.markers.length=0;calls.circles.length=0;}};
    const map = {setView(center,zoom){assert.equal(center.length,2); if (!calls.initialViews) {assert.equal(zoom,11);calls.initialViews++;} calls.zoom=zoom; return this;}, invalidateSize(){}, fitBounds(){assert.ok(calls.initialViews);calls.fits++;},
        getZoom(){return calls.zoom;},remove(){calls.removed++;},removeLayer(){calls.removedTiles++;}};
    const L = {
        map(){return map;},layerGroup(){return layer;},control:{scale(){return {addTo(){}};}},
        circle(center,opts){calls.circles.push({center,opts});return {addTo(){assert.ok(calls.initialViews,"setView must precede vector layer creation");return this;},getBounds(){assert.ok(calls.initialViews,"setView required for bounds");return {};}};},
        circleMarker(center,opts){const x={center,opts};calls.markers.push(x);return {
            bindPopup(p){x.popup=p;return this;},addTo(){return this;}
        };},
        divIcon(opts){return opts;},
        marker(center,opts){const x={center,opts,events:{}};calls.markers.push(x);return {
            bindPopup(p){x.popup=p;return this;},on(event,fn){x.events[event]=fn;return this;},
            addTo(){return this;},getLatLng(){return center;},openPopup(){calls.focused++; if (x.events.popupopen) x.events.popupopen();return this;}
        };},
        tileLayer(url,opts){calls.tiles.push({url,opts});return {on(){return this;},addTo(){return this;}};}
    };
    const makeNode=(tag, cls, text)=>Object.assign(elem(),{tag,cls,textContent:text});
    const controller=createNearbyMap(L,ui,makeNode,key=>calls.selections.push(key));
    return {controller,ui,calls,makeNode};
}
test("map plots origin and every filtered result with no online tiles by default",()=>{
    const {controller,ui,calls}=mapFixture();
    const items=rankFacilities(demoOrigin,demoFacilities,{radius:25});
    controller.update(demoOrigin,items,25,"demo");
    assert.equal(calls.initialViews,1);
    assert.equal(calls.markers.length,items.length+1);
    assert.equal(calls.circles[0].opts.radius,25000);
    assert.equal(calls.tiles.length,0);
    assert.match(ui.count.textContent,/3 facilities/);
    assert.equal(ui.panel.hidden,false);
    assert.equal(ui.toggle.disabled,false);
});
test("map popup preserves text and unverified status, without contact or directions",()=>{
    const {controller,calls}=mapFixture();
    controller.update(demoOrigin,[{row:{name:"<img src=x onerror=alert(1)>",lat:9.51,lon:76.51},distance:1.5}],5,"academic");
    const popup=calls.markers[1].popup;
    assert.equal(popup.children[0].textContent,"<img src=x onerror=alert(1)>");
    assert.match(popup.children[2].textContent,/Unverified source coordinates/);
    assert.equal(popup.tag,"div");
});
test("tiles require opt-in, toggle off, and clearing removes location layers",()=>{
    const {controller,ui,calls}=mapFixture();
    controller.update(demoOrigin,[],5,"academic");
    ui.toggle.listeners.click();
    assert.equal(calls.tiles.length,1);
    assert.match(calls.tiles[0].url,/^https:\/\/tile\.openstreetmap\.org\//);
    assert.match(calls.tiles[0].opts.attribution,/OpenStreetMap contributors/);
    ui.toggle.listeners.click();
    assert.equal(calls.removedTiles,1);
    controller.clear();
    assert.equal(calls.removed,1);
    assert.equal(ui.panel.hidden,true);
    assert.equal(ui.toggle.disabled,true);
});
test("filter updates replace previous markers without a tile request",()=>{
    const {controller,calls}=mapFixture();
    controller.update(demoOrigin,rankFacilities(demoOrigin,demoFacilities,{radius:25}),25,"demo");
    controller.update(demoOrigin,rankFacilities(demoOrigin,demoFacilities,{radius:5}),5,"demo");
    assert.equal(calls.markers.length,3);
    assert.equal(calls.circles[0].opts.radius,5000);
    assert.equal(calls.fits,2);
    assert.equal(calls.initialViews,1);
    assert.equal(calls.tiles.length,0);
});

test("one-click online search loads visible street map and subsequent filtering keeps it",()=>{
    const {controller,calls,ui}=mapFixture();
    const items=rankFacilities(demoOrigin,demoFacilities,{radius:25});
    assert.equal(controller.update(demoOrigin,items,25,"academic",{online:true,accuracy:20}),true);
    assert.equal(calls.tiles.length,1);
    assert.equal(calls.circles.length,2);
    assert.equal(ui.toggle.textContent,"Hide street map");
    controller.update(demoOrigin,items.slice(0,2),5,"academic");
    assert.equal(calls.tiles.length,1);
    assert.equal(calls.markers.length,3);
    ui.toggle.listeners.click();
    controller.update(demoOrigin,items,25,"academic");
    assert.equal(calls.tiles.length,1,"No tiles reloaded after hiding");
});
test("card selection opens its actual map marker, and stale selections fail safely",()=>{
    const {controller,calls}=mapFixture();
    const items=rankFacilities(demoOrigin,demoFacilities,{radius:25});
    controller.update(demoOrigin,items,25,"demo");
    assert.equal(controller.focus("demo-b"),true);
    assert.equal(calls.focused,1);
    assert.ok(calls.selections.includes("demo-b"));
    assert.equal(controller.focus("unknown"),false);
    controller.update(demoOrigin,items.slice(0,1),5,"demo");
    assert.equal(controller.focus("demo-b"),false);
    controller.clear();
    assert.equal(controller.focus("demo-a"),false);
});
test("live tracking is opt-in, throttled, stoppable, and ignores late callbacks",()=>{
    const {createLocationWatcher}=require("../app/static/js/nearby_hospitals.js");
    let tick=0,success,err,cleared=[],updates=[];
    const geo={watchPosition(ok,bad){success=ok;err=bad;return 42;},clearWatch(id){cleared.push(id);}};
    const tracker=createLocationWatcher(geo,pos=>updates.push(pos),()=>{},()=>tick);
    assert.equal(tracker.isActive(),false);
    assert.equal(tracker.start(),true);
    success("first");
    tick=500;success("throttled");
    tick=10000;success("second");
    assert.deepEqual(updates,["first","second"]);
    tracker.stop();
    assert.deepEqual(cleared,[42]);
    tick=20000;success("late");
    assert.deepEqual(updates,["first","second"]);
    err({code:1});
    assert.equal(tracker.isActive(),false);
});
test("live tracking error clears the browser watcher",()=>{
    const {createLocationWatcher}=require("../app/static/js/nearby_hospitals.js");
    let failure,cleared=[],errors=0;
    const tracker=createLocationWatcher({watchPosition(ok,bad){failure=bad;return 0;},
        clearWatch(id){cleared.push(id);}},()=>{},()=>errors++);
    tracker.start();
    failure({code:1});
    assert.deepEqual(cleared,[0]);
    assert.equal(errors,1);
    assert.equal(tracker.isActive(),false);
});
test("live tracking unavailable gracefully when browser does not support it",()=>{
    const {createLocationWatcher}=require("../app/static/js/nearby_hospitals.js");
    const tracker=createLocationWatcher(null,()=>{},()=>{});
    assert.equal(tracker.supported,false);
    assert.equal(tracker.start(),false);
});
test("recenter and CSS fullscreen fallback use the same map, clear restores layout",()=>{
    const {controller,calls,ui}=mapFixture();
    controller.update(demoOrigin,rankFacilities(demoOrigin,demoFacilities,{radius:25}),25,"demo");
    ui.recenter.listeners.click();
    assert.equal(calls.fits,2);
    ui.expand.listeners.click();
    assert.equal(ui.expand.attributes["aria-pressed"],"true");
    assert.equal(ui.panel.classList.contains("nearby-map-expanded"),true);
    ui.expand.listeners.click();
    assert.equal(ui.panel.classList.contains("nearby-map-expanded"),false);
    ui.expand.listeners.click();
    controller.clear();
    assert.equal(ui.expand.disabled,true);
    assert.equal(ui.panel.classList.contains("nearby-map-expanded"),false);
});
test("live watcher handles a synchronous browser failure without leaking an ID",()=>{
    const {createLocationWatcher}=require("../app/static/js/nearby_hospitals.js");
    const cleared=[];
    const tracker=createLocationWatcher({watchPosition(ok,bad){bad({code:1});return 10;},
        clearWatch(id){cleared.push(id);}},()=>{},()=>{});
    assert.equal(tracker.start(),false);
    assert.deepEqual(cleared,[10]);
});

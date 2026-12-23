const {test} = require("node:test");
const assert = require("node:assert/strict");
const {normalizeLocation, fresh, mapUrl, buildMessage, MAX_AGE_MS, init} =
    require("../app/static/js/emergency_sos.js");
const now = 1000000;
const location = normalizeLocation({latitude: 12.345678, longitude: 76.987654, accuracy: 36.1}, now);

test("normalizes coordinates without inventing an address", () => {
    assert.deepEqual(location, {lat:12.3457, lon:76.9877, accuracy:37, at:now});
    for (const coords of [{latitude:91, longitude:0, accuracy:1},{latitude:1,longitude:181,accuracy:1},
        {latitude:"9",longitude:1,accuracy:1},{latitude:1,longitude:0,accuracy:-1},
        {latitude:NaN,longitude:5,accuracy:2},null]) {
        assert.equal(normalizeLocation(coords,now),null);
    }
    assert.equal(normalizeLocation({latitude:0,longitude:0,accuracy:0},NaN),null);
});
test("rejects stale or future timestamps", () => {
    assert.equal(fresh(location,now),true);
    assert.equal(fresh(location,now-1),false);
    assert.equal(fresh(location,now+MAX_AGE_MS-1),true);
    assert.equal(fresh(location,now+MAX_AGE_MS),false);
    assert.equal(mapUrl(location,now+MAX_AGE_MS),null);
});
test("practice message never includes even an explicitly supplied location", () => {
    const text=buildMessage({mode:"practice",includeLocation:true,location,now});
    assert.match(text,/PRACTICE MESSAGE/);
    assert.doesNotMatch(text,/12\.3457|openstreetmap|assistance requested\.$/);
});
test("real location requires explicit inclusion and freshness", () => {
    const raw={mode:"help",location,now};
    assert.doesNotMatch(buildMessage(raw),/12\.3457|openstreetmap/);
    assert.match(buildMessage({...raw,includeLocation:true}),/12\.3457, 76\.9877/);
    assert.match(buildMessage({...raw,includeLocation:true}),/may not be the patient's location/);
    assert.doesNotMatch(buildMessage({...raw,includeLocation:true,now:now+MAX_AGE_MS}),/12\.3457|openstreetmap/);
    assert.match(mapUrl(location,now),/^https:\/\/www\.openstreetmap\.org\//);
});
test("family wording does not infer patient location or include profile name", () => {
    assert.match(buildMessage({mode:"help",family:true,profileName:"Private Name"}),/helping someone/);
    assert.doesNotMatch(buildMessage({mode:"help",family:true,profileName:"Private Name"}),/Private Name/);
    assert.throws(()=>buildMessage({mode:"dispatch"}));
});

// Minimal DOM fixture exercises event wiring without actual device permissions, network or clipboard.
function fixture() {
    const listeners = new Map();
    function element() {
        const obj={checked:false,disabled:false,hidden:false,value:"",textContent:"",
            handlers:{}, addEventListener(name,cb){this.handlers[name]=cb;},
            async emit(name,ev={}){return this.handlers[name]?.(ev);},
            removeAttribute(name){delete this[name];},focus(){},select(){}};
        return obj;
    }
    const ids = ["location-consent","locate","clear","location-status","location-result","include-location",
        "open-map","share-consent","copy","share","preview","mode-note","share-status","coordinate","accuracy"];
    const nodes=Object.fromEntries(ids.map(k=>[k,element()]));
    const practice=element(),help=element();
    practice.value="practice"; practice.checked=true; help.value="help";
    const panel={dataset:{family:"yes"},querySelectorAll:()=>[practice,help]};
    let requests=0, success, failure, copies=[], shared=[];
    const win={isSecureContext:true, navigator:{geolocation:{getCurrentPosition(s,f){requests++;success=s;failure=f;}},
        clipboard:{async writeText(t){copies.push(t);}}, async share(x){shared.push(x.text);}},
        addEventListener(name,cb){listeners.set(name,cb);},setTimeout(){return 1;},clearTimeout(){}};
    const doc={getElementById(id){return id==="emergency-sos"?{querySelector:()=>panel}:nodes[id.slice(3)];}};
    init(doc,win);
    return {nodes,practice,help,win,requests:()=>requests,copies,shared,
        success:()=>success({coords:{latitude:12.345678,longitude:76.987654,accuracy:10},timestamp:Date.now()}),
        failure:()=>failure({code:1}),leave:()=>listeners.get("pagehide")()};
}
test("no device permission or external share on initialization or practice clicks", async () => {
    const f=fixture(), n=f.nodes;
    assert.equal(f.requests(),0);
    assert.equal(n.locate.disabled,true);
    await n.locate.emit("click");
    await n.share.emit("click");
    assert.equal(f.requests(),0);
    assert.deepEqual(f.shared,[]);
});
test("real help needs location consent, then a separate sharing consent", async () => {
    const f=fixture(), n=f.nodes;
    f.practice.checked=false; f.help.checked=true; await f.help.emit("change");
    await n.locate.emit("click"); assert.equal(f.requests(),0);
    n["location-consent"].checked=true; await n["location-consent"].emit("change");
    await n.locate.emit("click"); assert.equal(f.requests(),1);
    f.success();
    assert.doesNotMatch(n.preview.value,/12\.3457/);
    n["include-location"].checked=true; await n["include-location"].emit("change");
    assert.match(n.preview.value,/12\.3457/);
    await n.copy.emit("click"); assert.deepEqual(f.copies,[]);
    n["share-consent"].checked=true; await n["share-consent"].emit("change");
    await n.copy.emit("click"); assert.match(f.copies[0],/12\.3457/);
    await n.share.emit("click"); assert.match(f.shared[0],/12\.3457/);
    await n.clear.emit("click"); assert.doesNotMatch(n.preview.value,/12\.3457/);
    assert.equal(n["share-consent"].checked,false);
    assert.equal(n["open-map"].href,undefined);
});
test("stale geolocation callback ignored after switching to practice", async () => {
    const f=fixture(),n=f.nodes;
    f.practice.checked=false; f.help.checked=true; await f.help.emit("change");
    n["location-consent"].checked=true; await n.locate.emit("click");
    f.help.checked=false; f.practice.checked=true; await f.practice.emit("change");
    f.success();
    assert.match(n.preview.value,/PRACTICE/);
    assert.equal(n["location-result"].hidden,true);
});
test("denial and page departure do not persist location", async () => {
    const f=fixture(),n=f.nodes;
    f.practice.checked=false; f.help.checked=true; await f.help.emit("change");
    n["location-consent"].checked=true; await n.locate.emit("click");
    f.failure(); assert.match(n["location-status"].textContent,/denied/);
    n["location-consent"].checked=true; await n.locate.emit("click"); f.success();
    f.leave(); assert.equal(n["location-result"].hidden,true);
});

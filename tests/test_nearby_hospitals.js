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

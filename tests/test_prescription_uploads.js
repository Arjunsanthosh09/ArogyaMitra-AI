const {test}=require("node:test");
const assert=require("node:assert/strict");
const {inspectSelection,formatSize,init,MAX_FILE_BYTES} = require("../app/static/js/prescription_uploads.js");

test("valid extension and byte boundary",()=>{
    for (const name of ["demo.JPG","demo.jpeg","demo.png","demo.PDF"]) {
        assert.equal(inspectSelection({name,size:MAX_FILE_BYTES}).ok,true);
    }
    assert.equal(inspectSelection({name:"demo.png",size:MAX_FILE_BYTES+1}).ok,false);
});

test("rejects empty, unsupported and path-shaped names",()=>{
    for (const file of [null,{name:"demo.html",size:10},{name:"demo.jpg.exe",size:10},
        {name:"../demo.png",size:10},{name:"C:\\demo.pdf",size:10},{name:"demo.png",size:0},
        {name:"demo.png",size:NaN},{name:"demo.png",size:"12"}]) {
        assert.equal(inspectSelection(file).ok,false);
    }
    assert.equal(inspectSelection({name:"demo.png",size:10},0).ok,false);
});

test("size formatting",()=>{
    assert.equal(formatSize(2048),"2.0 KiB");
    assert.equal(formatSize(1024*1024),"1.00 MiB");
    assert.equal(formatSize(NaN),"");
});

function fixture(){
    function el(){return {files:[],disabled:false,hidden:false,value:"",textContent:"Baseline",handlers:{},
        dataset:{maxSize:String(MAX_FILE_BYTES)},addEventListener(n,f){this.handlers[n]=f;},
        emit(n,event={}){return this.handlers[n]?.(event);},setCustomValidity(s){this.validity=s;},focus(){}};}
    const names=["upload-form","file","file-summary","file-name","file-size","clear-file","submit","file-status"];
    const nodes=Object.fromEntries(names.map(n=>[n,el()]));
    const listener={};
    init({getElementById:n=>nodes[n.slice(3)]},{addEventListener(n,f){listener[n]=f;}});
    return {nodes,listener};
}
test("selection is text-only and no submission without a valid file",()=>{
    const {nodes:n}=fixture();
    assert.equal(n.submit.disabled,true);
    let blocked=false;
    n["upload-form"].emit("submit",{preventDefault(){blocked=true;}});
    assert.equal(blocked,true);
    n.file.files=[{name:"<sample>.png",size:1024}];
    n.file.emit("change");
    assert.equal(n["file-name"].textContent,"<sample>.png");
    assert.equal(n["file-summary"].hidden,false);
    assert.equal(n.submit.disabled,false);
});
test("valid submit only once and restore after pageshow",()=>{
    const {nodes:n,listener}=fixture();
    n.file.files=[{name:"sample.pdf",size:1024}];
    n.file.emit("change");
    let blocked=0;
    n["upload-form"].emit("submit",{preventDefault(){blocked++;}});
    assert.equal(blocked,0);
    assert.equal(n.submit.disabled,true);
    n["upload-form"].emit("submit",{preventDefault(){blocked++;}});
    assert.equal(blocked,1);
    listener.pageshow();
    assert.equal(n.submit.disabled,false);
    n.file.files=[{name:"sample.pdf",size:MAX_FILE_BYTES+1}];
    n.file.emit("change");
    assert.equal(n.submit.disabled,true);
});

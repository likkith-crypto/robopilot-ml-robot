// Test the exact embedded JavaScript without a browser or third-party modules.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const root=path.resolve(__dirname,'..');
const html=fs.readFileSync(path.join(root,'index.html'),'utf8');
assert(!html.includes('__MODEL_JSON__'));
const elements={};
const ctx=new Proxy({},{get:()=>()=>{}});
function el(id){if(!elements[id])elements[id]={textContent:'',innerHTML:'',style:{},value:id==='seed'?'105':id==='controller'?'ml':'',getContext:()=>ctx};return elements[id];}
const sandbox={document:{getElementById:el},window:{addEventListener:()=>{}},requestAnimationFrame:()=>{},console,Math,Number,Array,Set,Blob:global.Blob,setTimeout,URL};
vm.createContext(sandbox);vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],sandbox);
const api=sandbox.window.RoboPilot,model=JSON.parse(fs.readFileSync(path.join(root,'models/policy.json'),'utf8'));
assert.equal(JSON.stringify(api.model),JSON.stringify(model));
let n=0;
for(const line of fs.readFileSync(path.join(root,'data/test.csv'),'utf8').trim().split(/\r?\n/).slice(1)){
    const values=line.split(',').slice(1,5).map(Number);
    let node=model.tree;
    while(node.feature!==undefined)node=values[node.feature]<=node.threshold?node.left:node.right;
    assert.equal(api.predict(values).action,node.prediction);n++;
}
for(const seed of [105,106,120,150,200]){
    el('seed').value=String(seed);el('newmap').onclick();
    for(let i=0;i<600;i++)api.step();
    const state=api.getState();assert.equal(state.frames,600);assert(Number.isFinite(state.robot.x));
    assert(state.robot.x>=12&&state.robot.x<=788);
    assert(state.robot.y>=12&&state.robot.y<=488);
}
el('reset').onclick();assert.equal(api.getState().frames,0);
assert(el('cm').innerHTML.includes('2985'));
console.log(`PASS: ${n} embedded tree predictions, 5 JavaScript simulation runs, reset, and results display.`);

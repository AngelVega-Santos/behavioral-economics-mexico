// Minimal DOM contract test in Node, not a real browser render.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync('docs/index.html','utf8');
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
class El{constructor(tag){this.tag=tag;this.children=[];this.style={};this.value='';this.events={}} append(...e){this.children.push(...e)}replaceChildren(...e){this.children=e}addEventListener(n,f){this.events[n]=f}click(){this.clicked=true}}
const nodes={};for(const m of html.matchAll(/id="([^"]+)"/g))nodes[m[1]]=new El(m[1]);
nodes.metricSelect.value='auc_prueba';
let lastDownload;
const document={getElementById:id=>nodes[id],createElement:tag=>{const e=new El(tag);if(tag==='a')e.click=()=>{lastDownload=e.download};return e}};
const ctx={document,console,Blob,URL,setTimeout};vm.runInNewContext(script,ctx);
assert.equal(nodes.stats.children.length,4);assert.equal(nodes.profiles.children.length,2);
assert.equal(nodes.effects.children.length,5);assert.equal(nodes.metrics.children.length,5);
nodes.dimension.value='mujer';nodes.dimension.events.change();assert.equal(nodes.grupos.children.length,2);
nodes.metricSelect.value='brier';nodes.metricSelect.events.change();assert.equal(nodes.metrics.children.length,5);
nodes.downloadGroup.onclick();assert.equal(lastDownload,'ahorro_por_grupo.csv');
nodes.downloadMetric.onclick();assert.equal(lastDownload,'metricas_ml.csv');
assert(nodes.calibration.children.length>0);
console.log('Dashboard: script ejecutado, render lógico, controles y nombres de descarga verificados en DOM simulado.');

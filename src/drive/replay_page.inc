R"page(<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>MetalPuffer Drive replay</title>
<style>
body{margin:0;background:#131519;color:#d9dce1;font:15px/1.45 -apple-system,system-ui,sans-serif}
main{max-width:1240px;margin:0 auto;padding:22px 20px 40px}
h1{font-size:22px;margin:0 0 2px;color:#f6f1e6}p{margin:0 0 14px;color:#9aa1ac}
canvas{display:block;border-radius:8px}#road{width:100%;cursor:crosshair}
.row{display:flex;gap:14px;align-items:center;margin:12px 0;flex-wrap:wrap}
button{background:#23272e;color:#e8eaee;border:1px solid #3a404a;border-radius:7px;padding:7px 12px;font:inherit;cursor:pointer}
button[aria-pressed=true]{background:#f4ead7;color:#17191d;border-color:#f4ead7}button:focus-visible,input:focus-visible,canvas:focus-visible{outline:2px solid #7fb4ff;outline-offset:2px}
input[type=range]{flex:1;min-width:120px;accent-color:#f4ead7}#clock{width:64px;text-align:right;font-variant-numeric:tabular-nums}
.low{display:grid;grid-template-columns:auto 1fr;gap:26px;margin-top:18px}@media(max-width:760px){.low{grid-template-columns:1fr}}
#map{width:400px;max-width:100%;image-rendering:pixelated;cursor:crosshair}
.axis{color:#9aa1ac;font-size:13px;margin-top:5px;display:flex;justify-content:space-between;max-width:400px}
table{border-collapse:collapse}td{padding:5px 14px 5px 0;font-variant-numeric:tabular-nums}td.n{text-align:right;color:#f6f1e6}
.key{display:inline-block;width:20px;text-align:center;font-weight:700}#pick{margin-top:14px;min-height:46px;color:#d9dce1}
.low.plan{grid-template-columns:minmax(0,652px) minmax(240px,1fr)}@media(max-width:900px){.low.plan{grid-template-columns:minmax(0,1fr)}}
#groups{overflow-x:auto}#groups table{width:100%;font-size:12px;font-variant-numeric:tabular-nums}
#groups th{padding:2px;color:#aeb7c6;font-weight:500}#groups th:first-child{position:sticky;left:0;background:#131519;z-index:1;white-space:nowrap}
#groups .winner{color:#f4ead7;font-weight:700}#groups td{padding:1px}
#groups button{border:0;width:100%;min-width:20px;height:22px;border-radius:3px;color:#141519;padding:0;font-weight:700}
#groups button[aria-pressed=true]{box-shadow:inset 0 0 0 2px #fff,inset 0 0 0 4px #15191c}
#groups button:focus-visible{outline-offset:0}
</style><main><h1 id="t"></h1><p id="s"></p>
<canvas id="road" tabindex="0" aria-label="Top-down road with every simulated path"></canvas>
<div class="row"><button id="play">Play</button><input id="tick" type="range" min="0" value="0" aria-label="Time"><span id="clock"></span></div>
<div class="row" id="runs"></div>
<div class="low"><div id="groups" hidden></div><div id="lattice"><canvas id="map" width="100" height="100" aria-label="Outcome of each first command"></canvas>
<div class="axis"><span>&larr; full right</span><span>steering</span><span>full left &rarr;</span></div><div class="axis"><span>top: full throttle, bottom: full brake</span></div></div>
<div><table id="tally"></table><div id="pick"></div><p>Click a path or a cell to follow one future. Space plays, the arrow keys step.</p></div></div></main>
<script>
const D=/*DATA*/;
const un=(s,T)=>{const b=Uint8Array.from(atob(s),c=>c.charCodeAt(0));return new T(b.buffer)};
const P=un(D.paths,Int16Array),M=un(D.meta,Uint8Array),N=D.lanes,H=D.ticks,W=H+1;
const S=D.responses?.length, cells=[];
D.runs.forEach(r=>r.c=un(r.cars,Int16Array));
const KIND=[["Live at horizon","#35c2ae","\u25CF"],["Crashed","#f0a030","\u2715"],["Left the road","#c58af0","\u25B2"],["Reached the goal","#a5e65a","\u25B8"]];
if(S){KIND[0][0]="Moving at horizon";KIND.push(["Stopped at horizon","#83adf6","\u25A0"])}
const order=S?[0,4,2,1,3]:[0,2,1,3];
const $=i=>document.getElementById(i),road=$("road"),g=road.getContext("2d"),lay=document.createElement("canvas"),L=lay.getContext("2d");
const X0=-9,X1=39,Y0=-3,Y1=D.roadLanes*3.5+.6,CSS=1200,Z=CSS/(X1-X0),R=2,HH=Math.round((Y1-Y0)*Z);
for(const c of[road,lay]){c.width=CSS*R;c.height=HH*R}g.scale(R,R);L.scale(R,R);
const px=x=>(x-X0)*Z,py=y=>HH-(y-Y0)*Z;
let t=0,drawn=0,sel=-1,run=0,timer=0;
const at=(i,s,k)=>P[(i*W+s)*3+k];
function wipe(){L.clearRect(0,0,CSS,HH);drawn=0}
function grow(to){if(to<drawn)wipe();for(let s=drawn+1;s<=to;s++)for(const k of order){L.beginPath();for(let i=0;i<N;i++)if(M[i*2]==k&&M[i*2+1]>=s){L.moveTo(px(at(i,s-1,0)/100),py(at(i,s-1,1)/100));L.lineTo(px(at(i,s,0)/100),py(at(i,s,1)/100))}
L.strokeStyle=KIND[k][1];L.globalAlpha=N>3000?.16:.35;L.lineWidth=1;L.stroke();
if(k){L.beginPath();for(let i=0;i<N;i++)if(M[i*2]==k&&M[i*2+1]==s){const x=px(at(i,s,0)/100),y=py(at(i,s,1)/100);L.rect(x-1,y-1,2,2)}L.fillStyle=KIND[k][1];L.globalAlpha=.55;L.fill()}}L.globalAlpha=1;drawn=to}
function car(x,y,a,fill,line){g.save();g.translate(px(x),py(y));g.rotate(-a);const l=4.5*Z,w=1.8*Z;g.beginPath();g.roundRect(-l/2,-w/2,l,w,6);if(fill){g.fillStyle=fill;g.fill()}if(line){g.strokeStyle=line;g.lineWidth=2;g.stroke()}
g.fillStyle=line||"#16181c";g.globalAlpha=.55;g.fillRect(l*.14,-w*.38,l*.12,w*.76);g.restore()}
function draw(){grow(t);g.fillStyle="#131519";g.fillRect(0,0,CSS,HH);const top=(D.roadLanes-1)*3.5+2.25;g.fillStyle="#24272d";g.fillRect(0,py(top),CSS,(top+2.25)*Z);
g.strokeStyle="#6b727e";g.lineWidth=2;for(const y of[-2.25,top]){g.beginPath();g.moveTo(0,py(y));g.lineTo(CSS,py(y));g.stroke()}
g.setLineDash([22,30]);for(let l=1;l<D.roadLanes;l++){g.beginPath();g.moveTo(0,py(l*3.5-1.75));g.lineTo(CSS,py(l*3.5-1.75));g.stroke()}g.setLineDash([]);
g.drawImage(lay,0,0,CSS,HH);
const r=D.runs[run],n=D.cars.length,last=r.c.length/3/n-1,s=Math.min(t,last),free=sel>=0&&sel!=r.id;
for(let i=1;i<n;i++){if(S&&free&&D.cars[i]!=2)continue;const o=(s*n+i)*3;car(r.c[o]/100,r.c[o+1]/100,r.c[o+2]/1e4,free&&D.cars[i]!=2?null:D.cars[i]==2?"#7d3b36":"#4a5361",free&&D.cars[i]!=2?"#4a5361":null)}
let hue="#f4ead7",get=(q,k)=>r.c[q*n*3+k],end=last;
if(sel>=0){get=(q,k)=>at(sel,q,k);end=M[sel*2+1];hue=KIND[M[sel*2]][1]}
const q=Math.min(t,end);g.beginPath();for(let k=0;k<=q;k++){const x=px(get(k,0)/100),y=py(get(k,1)/100);k?g.lineTo(x,y):g.moveTo(x,y)}g.strokeStyle="#f4ead7";g.lineWidth=3;g.stroke();
car(get(q,0)/100,get(q,1)/100,get(q,2)/1e4,hue,"#17191d");
$("clock").textContent=(t*.05).toFixed(2)+" s";$("tick").value=t}
function command(row){
  const [a,s]=D.commands[row],pct=v=>Math.round(100*Math.abs(v))+"%";
  return (a===0?"coast":pct(a)+(a<0?" brake":" throttle"))+" · "+(s===0?"straight":pct(s)+(s<0?" right":" left"));
}
function describe(i){
  const scenario=i%S,[gap,speed]=D.responses[scenario],row=Math.floor(i/S);
  return (row<D.proposals?"PPO rank "+(row+1):"Fallback")+" · maneuver #"+D.maneuvers[row]+" · "+command(row)+" · scenario "+scenario+" · "+(scenario===0?"unchanged traffic":
    gap.toFixed(1)+" s headway, "+(speed>0?"+":"")+speed.toFixed(0)+" m/s target speed change");
}
function tell(){const r=D.runs[run];[...$("runs").children].forEach((b,i)=>b.setAttribute("aria-pressed",i==run&&(sel<0||sel==r.id)));
if(sel>=0&&sel!=r.id){const e=M[sel*2];$("pick").innerHTML="<b>Future #"+sel+"</b>: "+KIND[e][0].toLowerCase()+" at "+(M[sel*2+1]*.05).toFixed(2)+" s. "+(S?"Moving traffic omitted because the reconstructed path did not match.":"Outlined traffic is from the run named \u201C"+r.label+"\u201D; traffic in this future may have reacted differently.")}
else $("pick").innerHTML="<b>"+r.label+"</b>: "+r.note;
if(S){
  $("groups").querySelector('[aria-pressed=true]')?.setAttribute("aria-pressed",false);
  if(sel>=0){
    cells[sel].setAttribute("aria-pressed",true);
    const detail=document.createElement("div");detail.textContent=describe(sel);$("pick").prepend(detail);
  }
}}
function choose(i){sel=i;const k=D.runs.findIndex(r=>r.id==i);if(k>=0)run=k;tell();draw()}
function play(on){clearInterval(timer);timer=0;$("play").textContent=on?"Pause":"Play";if(on){if(t>=H)t=0;timer=setInterval(()=>{if(t>=H)return play(false);t++;draw()},80)}}
$("t").textContent=N.toLocaleString("en")+" futures from one paused moment";$("s").textContent="Scene "+D.title+". "+(H*.05).toFixed(2)+" seconds from the same instant, "+D.driver+". Every line is a recorded GPU path.";
const count=KIND.map(()=>0);for(let i=0;i<N;i++)count[M[i*2]]++;
$("tally").innerHTML=KIND.map((k,i)=>'<tr><td><span class="key" style="color:'+k[1]+'">'+k[2]+"</span> "+k[0]+'</td><td class="n">'+count[i].toLocaleString("en")+"</td></tr>").join("");
D.runs.slice(0,D.buttons).forEach((r,i)=>{const b=document.createElement("button");b.textContent=r.label;b.onclick=()=>{run=i;sel=r.id;tell();draw()};$("runs").append(b)});
if(S){
  $("lattice").hidden=true;
  const area=$("groups");area.hidden=false;area.parentElement.classList.add("plan");
  const caption=document.createElement("p");
  caption.textContent="Rows follow PPO rank. ★ marks the chosen maneuver."+(D.proposals<D.maneuvers.length?" F marks a fallback.":"")+" Columns show traffic responses. Column 0 keeps traffic unchanged.";
  const winner=D.chosen/S, results=Array.from({length:S},(_,s)=>M[(D.chosen+s)*2]);
  $("s").append(document.createElement("br"), "Chosen maneuver #"+D.maneuvers[winner]+" · "+command(winner)+
    " · "+results.filter(e=>e===1||e===2).length+" failures, "+results.filter(e=>e===4).length+" stops and "+
    results.filter(e=>e===3).length+" goals across "+S+" simulated responses.");
  const table=document.createElement("table");area.append(caption,table);
  table.setAttribute("aria-label","Maneuvers by traffic scenario");
  const header=table.insertRow();
  function heading(tr,text,scope){const th=document.createElement("th");th.scope=scope;th.textContent=text;tr.append(th);return th}
  heading(header,"ID","col");
  for(let s=0;s<S;s++)heading(header,s,"col");
  D.maneuvers.forEach((id,row)=>{
    const tr=table.insertRow();
    const th=heading(tr,(winner===row?"★ ":"")+(row>=D.proposals?"F ":"")+"#"+id,"row");
    th.title=command(row);
    if(winner===row)th.className="winner";
    for(let s=0;s<S;s++){
      const i=row*S+s,[label,color,symbol]=KIND[M[2*i]],b=document.createElement("button");
      b.title=describe(i)+" · "+label;b.setAttribute("aria-label",b.title);b.setAttribute("aria-pressed",false);
      b.textContent=symbol;b.style.background=color;b.onclick=()=>choose(i);tr.insertCell().append(b);cells.push(b);
    }
  });
}else{
const m=$("map").getContext("2d"),im=m.createImageData(100,100);for(let i=0;i<N;i++){const c=parseInt(KIND[M[i*2]][1].slice(1),16),o=((99-Math.floor(i/100))*100+i%100)*4;im.data.set([c>>16,c>>8&255,c&255,255],o)}m.putImageData(im,0,0);
$("map").onclick=e=>{const b=$("map").getBoundingClientRect(),i=(99-Math.min(99,Math.floor((e.clientY-b.top)/b.height*100)))*100+Math.min(99,Math.floor((e.clientX-b.left)/b.width*100));if(i<N)choose(i)};
}
road.onclick=e=>{const b=road.getBoundingClientRect(),x=((e.clientX-b.left)/b.width*(X1-X0)+X0)*100,y=(Y1-(e.clientY-b.top)/b.height*(Y1-Y0))*100;let best=1e9,w=-1;for(let i=0;i<N;i++)for(let s=0;s<=Math.min(t,M[i*2+1]);s++){const d=(at(i,s,0)-x)**2+(at(i,s,1)-y)**2;if(d<best){best=d;w=i}}if(w>=0)choose(w)};
$("tick").max=H;$("tick").oninput=e=>{play(false);t=+e.target.value;draw()};$("play").onclick=()=>play(!timer);
onkeydown=e=>{if(e.target.tagName=="BUTTON"&&e.key==" ")return;if(e.key==" "){e.preventDefault();play(!timer)}else if(e.target.id!="tick"&&(e.key=="ArrowRight"||e.key=="ArrowLeft")){play(false);t=Math.max(0,Math.min(H,t+(e.key=="ArrowRight"?1:-1)));draw()}};
t=H;choose(S?D.chosen:-1);
</script></html>)page"

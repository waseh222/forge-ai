"use strict";
const $ = id => document.getElementById(id);
const paths = {
  panels:"M3 4h18v16H3zM3 9h18M10 9v11",
  clock:"M3 11a9 9 0 1 1 2 7M3 5v6h6M12 7v5l3 2",
  box:"M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5M12 12v10M8 5l9 5",
  sun:"M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5",
  moon:"M21 14a9 9 0 0 1-11-11 9.5 9.5 0 1 0 11 11z",
  layers:"m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5",
  git:"M2 12h6m8 0h6M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0",
  code:"m7 7-5 5 5 5m10-10 5 5-5 5M14 4l-4 16",
  download:"M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",down:"m6 9 6 6 6-6",
  tune:"M3 6h6m4 0h8M3 12h11m4 0h3M3 18h3m4 0h11M9 4h4v4H9zm5 6h4v4h-4zm-8 6h4v4H6z",
  reset:"M3 4v6h6M3 10a9 9 0 1 1 2 8",play:"M6 4v16l13-8z",
  activity:"M2 12h5l3-9 4 18 3-9h5",chart:"M3 3v18h18M6 15l5-6 4 3 6-7",
  copy:"M9 9h12v12H9zM5 15H3V3h12v2",
  x:"M6 6l12 12M6 18 18 6",trash:"M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7",
  shield:"m12 2 8 3v6q0 7-8 11-8-4-8-11V5zM8 11l3 3 5-5",
  calendar:"M3 5h18v16H3zM3 10h18M8 3v4m8-4v4",
  check:"M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M8 12l3 3 5-6",
  table:"M3 4h18v16H3zM3 10h18M3 15h18M10 4v16",
  target:"M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0M12 12h.1",
  bars:"M5 20V9m7 11V4m7 16v-7",database:"M4 6a8 3 0 1 0 16 0A8 3 0 1 0 4 6M4 6v12c0 4 16 4 16 0V6M4 12c0 4 16 4 16 0",
  arrow:"M4 12h16m-7-7 7 7-7 7",timer:"M20 14a8 8 0 1 1-16 0 8 8 0 1 1 16 0M12 14l3-4M10 2h4m-2 0v4"
};
function svgNode(tag, attrs, label) {
  const node=document.createElementNS("http://www.w3.org/2000/svg",tag);
  for (const [key,value] of Object.entries(attrs)) node.setAttribute(key,value);
  if (label!==undefined) node.textContent=label;
  return node;
}
function icon(name) {
  const v=svgNode("svg",{viewBox:"0 0 24 24",width:18,height:18,fill:"none",stroke:"currentColor",
    "stroke-width":1.75,"stroke-linecap":"round","stroke-linejoin":"round","aria-hidden":true});
  v.append(svgNode("path",{d:paths[name]}));return v;
}
function el(tag,cls="",...parts) {
  const node=document.createElement(tag);
  if(cls) node.className=cls;
  node.append(...parts);return node;
}
function button(label,action,symbol,cls="") {
  const b=el("button",cls);
  b.type="button";b.addEventListener("click",action);
  if(symbol)b.append(icon(symbol));
  b.append(label);return b;
}
document.querySelectorAll("[data-icon]").forEach(n=>n.replaceWith(icon(n.dataset.icon)));
const tasks={recommendation:"Recommendation",ranking:"Ranking",classification:"Classification",regression:"Regression",dimensionality_reduction:"PCA",
  clustering:"Clustering",anomaly_detection:"Anomaly detection",forecasting:"Forecasting"};
const families={item_cosine:"Item cosine similarity",popularity:"Popularity",naive:"Last value",seasonal_naive:"Seasonal naive",lag_ridge:"Lagged ridge",
  logistic:"Logistic regression",ridge:"Ridge regression",pca:"PCA",kmeans:"K-Means",ensemble:"Voting ensemble"};
const labels={ndcg:"NDCG",baseline_ndcg:"Popularity NDCG",hit_rate:"Hit rate",mae:"Mean absolute error",rmse:"Root mean squared error",naive_mae:"Baseline MAE",
  naive_rmse:"Baseline RMSE",r2:"R²",accuracy:"Accuracy",macro_f1:"Macro F1",refit_rows:"Refit rows",
  test_rows:"Holdout rows",train_rows:"Training rows",reconstruction_mse:"Reconstruction MSE",
  mean_squared_distance:"Mean squared distance",explained_variance_ratio:"Explained variance",
  mean_anomaly_score:"Mean anomaly score",anomaly_count:"Flagged rows",anomaly_rate:"Anomaly rate",
  silhouette:"Silhouette score",inertia:"Inertia"};
const title = name=>name.replace(/[_-]+/g," ").replace(/^./,c=>c.toUpperCase());
const label = key=>labels[key]||title(key);
const num = n=>n==null?"N/A":typeof n!=="number"?String(n):
  (Math.abs(n)>1e8 || (Math.abs(n)<0.001 && n!==0))?n.toExponential(3):
  n.toLocaleString("en-US",{maximumFractionDigits:4});
const metric = (k,v)=>v!=null&&["accuracy","anomaly_rate","explained_variance_ratio"].includes(k)?
  (v*100).toFixed(1)+"%":num(v);
const pretty = object=>JSON.stringify(object,null,2);
const byId = new Map();
const runs=[];
let schema,info,timeSeries,ranking,active,mode="visual",token="",observer,toastTimer,busy=false;
function status(ready,text) {
  $("status").classList.toggle("ready",ready);$("status").lastElementChild.textContent=text;
}
function notify(text) {
  clearTimeout(toastTimer);$("notice").textContent=text;$("notice").hidden=false;
  toastTimer=setTimeout(()=>$("notice").hidden=true,2400);
}
function theme(light) {
  document.documentElement.classList.toggle("light",light);
  $("theme").replaceChildren(icon(light?"moon":"sun"));
  $("theme").setAttribute("aria-label",light?"Switch to dark mode":"Switch to light mode");
}
$("theme").onclick=()=>theme(!document.documentElement.classList.contains("light"));
$("host").textContent=location.host;
async function api(path,body) {
  const headers={};
  if(token)headers.Authorization="Bearer "+token;
  if(body)headers["Content-Type"]="application/json";
  let res;
  try {
    res=await fetch(path,{headers,method:body?"POST":"GET",body:body?JSON.stringify(body):undefined,
      cache:"no-store",signal:AbortSignal.timeout(30000)});
  } catch {
    status(false,"Disconnected");throw new Error("Local server unavailable. Check that your site is running and retry.");
  }
  if(res.status===401) {
    token="";$("workspace").hidden=true;$("loading").hidden=true;$("lock").hidden=false;
    status(false,"Locked");$("token").focus();throw new Error("Enter a valid local token.");
  }
  status(true,"Localhost");
  const json=await res.json();
  if(!res.ok)throw new Error(typeof json.detail==="string"?json.detail:"Check the input values and try again.");
  return json;
}
$("login").onsubmit=e=>{
  e.preventDefault();token=$("token").value;$("token").value="";init();
};
function pair(key,value,symbol) {
  const k=el("span","",key);
  if(symbol)k.prepend(icon(symbol));
  return el("div","row",k,el("strong","",String(value)));
}
function stampAt(step) {
  const last=schema.last_timestamp;
  const iso = last.length===10?last+"T00:00:00Z":last.endsWith("Z")?last:last+"Z";
  return new Date(Date.parse(iso)+step*schema.interval_seconds*1000).toISOString().replace(".000Z","Z").slice(0,last.length);
}
function dateLabel(stamp,axis=false) {
  const [day,time]=stamp.split("T");
  const [year,month,d]=day.split("-");
  const date=["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"][Number(month)-1]+" "+Number(d);
  const clock=time?.slice(0,schema.interval_seconds%60?8:5);
  if(axis) {
    if(!time||schema.interval_seconds>=86400)return date;
    return schema.interval_seconds*active.data.length<=86400?clock:date+" "+clock;
  }
  return time?date+", "+clock+(stamp.endsWith("Z")?" UTC":""):date+", "+year;
}
function intervalText() {
  const seconds=schema.interval_seconds;
  for(const [unit,n] of [["day",86400],["hour",3600],["minute",60],["second",1]]) {
    if(seconds%n===0)return seconds/n+" "+unit+(seconds===n?"":"s");
  }
}
function makeHorizon() {
  const max=schema.parameters.horizon;
  const wrap=el("div");
  const name=el("label","","Forecast horizon");name.htmlFor="steps";
  const input=el("input");input.id="steps";input.type="number";input.min=1;input.max=max;
  input.required=true;input.value=max;
  const adjust=n=>{input.value=Math.min(max,Math.max(1,Number(input.value)+n));sync();changed();};
  const sub=button("−",()=>adjust(-1)),add=button("+",()=>adjust(1));
  sub.setAttribute("aria-label","Decrease steps");add.setAttribute("aria-label","Increase steps");
  const slider=el("input");slider.type="range";slider.min=1;slider.max=max;
  slider.setAttribute("aria-label","Forecast steps");slider.disabled=max===1;
  slider.oninput=()=>{input.value=slider.value;sync();};
  const end=pair("Ends","", "arrow");
  const sync=()=>{
    const n=Number(input.value);
    slider.value=n;slider.style.setProperty("--progress",((n-1)/Math.max(1,max-1))*100+"%");
    sub.disabled=n<=1;add.disabled=n>=max;
    end.lastChild.textContent=input.validity.valid?dateLabel(stampAt(n)):"—";
  };
  input.oninput=sync;sync();
  wrap.append(name,el("div","stepper",sub,input,add));
  if(max>1)wrap.append(slider,el("div","range-labels row",el("span","","1 step"),el("span","",max+" steps")));
  $("fields").append(wrap,el("div","times",pair("Interval",intervalText(),"clock"),
    pair("Starts",dateLabel(stampAt(1)),"calendar"),end));
}
function makeRankingFields() {
  const field=(id,label,element)=>{
    const name=el("label","",label);name.htmlFor=id;element.id=id;
    $("fields").append(el("div","",name,element));
  };
  const user=el("input");user.maxLength=128;user.required=true;user.autocomplete="off";
  user.value=info.preview_user;
  field("user","User ID",user);
  const k=el("input");k.type="number";k.required=true;k.min=1;k.max=100;k.value=schema.parameters.k;
  field("count","Number of results",k);
  const candidates=el("textarea");candidates.rows=3;
  candidates.placeholder="One item ID per line, or leave empty for the full catalog";
  field("candidates","Candidate items",candidates);
  const seen=el("select");
  seen.append(new Option("Hide previously seen items","hide"),new Option("Include previously seen items","show"));
  field("seen","History filter",seen);
}
function makeFields() {
  byId.clear();$("fields").replaceChildren();
  if(ranking)return makeRankingFields();
  if(timeSeries)return makeHorizon();
  schema.features.forEach((key,i)=>{
    const group=el("div"),name=el("label","",key);
    name.htmlFor="f"+i;
    const input=el("input");input.id=name.htmlFor;input.autocomplete="off";input.required=!schema.nullable;
    if(schema.categorical.includes(key)) {
      const list=el("datalist");list.id="list"+i;
      for(const option of info.categories[key])list.append(new Option(option,option));
      input.setAttribute("list",list.id);input.maxLength=256;group.append(list);
      name.append(el("small","","Category"));
    } else {input.type="number";input.step="any";input.inputMode="decimal";}
    input.value=info.defaults[key]??"";
    input.placeholder=schema.nullable?"Use training default":"Required";
    group.append(name,input);$("fields").append(group);byId.set(key,input);
  });
  if(schema.nullable)$("fields").append(el("p","hint","Blank fields use training medians or modes."));
}
function values() {
  if(ranking){
    const input={user_id:$("user").value.trim(),k:$("count").valueAsNumber,include_seen:$("seen").value==="show"};
    const ids=$("candidates").value.split("\n").map(s=>s.trim()).filter(Boolean);
    if(ids.length)input.candidates=ids;
    return input;
  }
  if(timeSeries)return {steps:Number($("steps").value)};
  return {features:Object.fromEntries(Array.from(byId,([name,input])=>[name,
    input.value.trim()===""?null:input.type==="number"?input.valueAsNumber:input.value.trim()]))};
}
function changed() {
  if(!active)return;
  const dirty=JSON.stringify(values())!==JSON.stringify(active.input);
  $("request-status").classList.toggle("changed",dirty);
  $("request-status").replaceChildren(icon(dirty?"clock":"check"),dirty?"Inputs changed · Previous result":
    active.status+" · "+active.ms+" ms");
}
$("editor").oninput=changed;
$("reset").onclick=()=>{makeFields();$("error").textContent="";changed();};
function metrics() {
  const m=info.metrics;
  $("metric-info").textContent=(timeSeries?"Final horizon":"Holdout")+" · "+m.test_rows+" observations";
  const order=ranking?["precision","recall","hit_rate","ndcg"]:{
    forecasting:["mae","rmse","naive_mae","naive_rmse"],
    classification:["accuracy","macro_f1","train_rows","test_rows"],
    regression:["mae","rmse","r2","train_rows"],
    clustering:["silhouette","inertia","mean_squared_distance","train_rows"],
    dimensionality_reduction:["explained_variance_ratio","reconstruction_mse","train_rows","test_rows"],
    anomaly_detection:["anomaly_rate","anomaly_count","mean_anomaly_score","train_rows"]
  }[schema.task];
  const symbols=["target","activity","bars","database"];
  $("metrics").replaceChildren(...order.map((k,i)=>el("div","stat",
    el("div","tile",icon(symbols[i])),el("div","",el("div","stat-label",label(k)+(ranking?" @ "+schema.parameters.k:"")),el("div","value",metric(k,m[k]))))));
}
function table(headers,rows) {
  const line=(tag,values)=>el("tr","",...values.map(v=>el(tag,"",String(v))));
  return el("div","scroll",el("table","",el("thead","",line("th",headers)),el("tbody","",...rows.map(r=>line("td",r)))));
}
function tracks(values,percent=false) {
  const box=el("div","tracks");
  const max=percent?1:Math.max(1e-99,...values.map(([,v])=>Math.abs(v)));
  for(const [key,v] of values) {
    const fill=el("b",v<0?"neg":"");fill.style.width=Math.min(100,100*Math.abs(v)/max)+"%";
    box.append(el("div","track",el("div","row",el("span","",key),el("span","",percent?(v*100).toFixed(1)+"%":num(v))),el("div","",fill)));
  }
  return box;
}

function plot(container,points) {
  const v=points.map(p=>p.prediction),lo=Math.min(...v),hi=Math.max(...v);
  const svg=svgNode("svg",{class:"plot",tabindex:0,role:"img",
    "aria-label":"Forecast line. Use arrow keys to inspect points or switch to Table for all values."});
  const tip=el("div","tooltip");tip.hidden=true;
  container.append(svg,tip);
  let index=v.indexOf(hi);
  function draw() {
    const w=container.clientWidth,h=container.clientHeight;
    if(w<80||h<80)return;
    svg.replaceChildren();tip.hidden=true;
    const defs=svgNode("defs",{}),gradient=svgNode("linearGradient",{id:"area",x1:0,x2:0,y1:0,y2:1});
    for(const [offset,opacity] of [[0,.35],[.65,.10],[1,.015]]) {
      gradient.append(svgNode("stop",{offset,"stop-color":"var(--line)","stop-opacity":opacity}));
    }
    defs.append(gradient);svg.append(defs);
    const span=hi-lo||Math.max(Math.abs(hi)*.1,1);
    const bottom=lo-span*.12,top=hi+span*.14;
    const mark=n=>Math.abs(n)>99999||span<0.001?n.toExponential(2):n.toFixed(span>10?0:span>1?1:3);
    const left=Math.max(34,Math.max(mark(bottom).length,mark(top).length)*7.5+10),right=w-19,base=h-31;
    const x=i=>v.length===1?(left+right)/2:left+(right-left)*i/(v.length-1);
    const y=n=>base-(n-bottom)/(top-bottom)*(base-12);
    for(let i=0;i<=4;i++){
      const tick=bottom+(top-bottom)*i/4;
      svg.append(svgNode("line",{class:"grid",x1:left,y1:y(tick),x2:right,y2:y(tick)}),
        svgNode("text",{x:left-10,y:y(tick)+4,"text-anchor":"end"},mark(tick)));
    }
    const spacing=dateLabel(points[0].timestamp,true).length>8?122:76;
    const ticks=Math.min(v.length,Math.max(2,Math.floor((right-left)/spacing)+1));
    for(let i=0;i<ticks;i++){
      const j=Math.round((v.length-1)*i/Math.max(1,ticks-1));
      svg.append(svgNode("text",{x:x(j),y:h-6,"text-anchor":i===ticks-1&&ticks>1?"end":i===0&&ticks>1?"start":"middle"},
        dateLabel(points[j].timestamp,true)));
    }
    const line=v.map((n,i)=>(i?"L":"M")+x(i)+" "+y(n)).join(" ");
    svg.append(svgNode("path",{d:line+" L"+x(v.length-1)+" "+base+" L"+x(0)+" "+base+" Z",fill:"url(#area)"}),
      svgNode("path",{class:"series",d:line}));
    if(v.length<=40)v.forEach((n,i)=>svg.append(svgNode("circle",{class:"marker",cx:x(i),cy:y(n),r:3.4})));
    const cursor=svgNode("line",{class:"cursor",y1:12,y2:base});
    const halo=svgNode("circle",{r:11,fill:"var(--line)",opacity:.2});
    const dot=svgNode("circle",{r:5.5,class:"marker"});
    svg.append(cursor,halo,dot);
    function highlight(i,show) {
      index=Math.max(0,Math.min(v.length-1,i));
      const cx=x(index),cy=y(v[index]);
      cursor.setAttribute("x1",cx);cursor.setAttribute("x2",cx);cursor.setAttribute("opacity",show?1:.38);
      for(const c of [halo,dot]) {c.setAttribute("cx",cx);c.setAttribute("cy",cy);}
      tip.hidden=!show;
      if(show){
        tip.replaceChildren(dateLabel(points[index].timestamp),el("strong","",num(v[index])));
        tip.style.left=Math.max(0,Math.min(w-tip.offsetWidth,cx+tip.offsetWidth+14>w?cx-tip.offsetWidth-12:cx+12))+"px";
        tip.style.top=Math.max(0,Math.min(h-tip.offsetHeight,cy-tip.offsetHeight/2))+"px";
      }
    }
    highlight(index,false);
    svg.onpointermove=e=>highlight(Math.round((e.clientX-svg.getBoundingClientRect().left-left)/(right-left)*(v.length-1)),true);
    svg.onpointerdown=svg.onpointermove;
    svg.onpointerleave=()=>highlight(v.indexOf(hi),false);
    svg.onfocus=()=>highlight(index,true);
    svg.onblur=svg.onpointerleave;
    svg.onkeydown=e=>{
      if(["ArrowLeft","ArrowRight","Home","End"].includes(e.key)){
        e.preventDefault();highlight(({ArrowLeft:index-1,ArrowRight:index+1,Home:0,End:v.length-1})[e.key],true);
      }
    };
  }
  observer=new ResizeObserver(draw);observer.observe(container);draw();
}
function visualize(out,data) {
  if(ranking){
    const popularity=active.raw.cold_start||schema.estimator==="popularity";
    const heading=active.raw.cold_start?"New user · Popular items":popularity?"Popular items":"Personalized ranking";
    out.append(el("h3","",heading));
    if(data.length){
      out.append(tracks(data.map((row,i)=>[(i+1)+". "+row.item_id,row.score])),
        el("p","hint",popularity?"Scores show the share of users who interacted with each item.":
          "Scores show weighted similarity to the user’s history. Bars are relative to the top score."));
    }else out.append(el("p","hint","No eligible items. Include previously seen items or change the candidate list."));
    return;
  }
  if(timeSeries) {
    const v=data.map(x=>x.prediction);
    const summary=el("div","summary");
    for(const [key,n] of [["Average",v.reduce((a,b)=>a+b,0)/v.length],["Minimum",Math.min(...v)],["Maximum",Math.max(...v)]]){
      summary.append(el("div",key==="Average"?"key":"",el("div","caption",key),el("div","value",Math.abs(n)>1e7||Math.abs(n)<.01?num(n):n.toFixed(2))));
    }
    const chart=el("div","chart");out.append(summary,chart);plot(chart,data);return;
  }
  if(schema.task==="dimensionality_reduction"){
    out.append(el("h3","","Component scores"),tracks(data.map((v,i)=>["PC "+(i+1),v])),
      el("p","hint","Bar length shows absolute magnitude. Negative coordinates are marked with a minus sign."));return;
  }
  if(schema.task==="anomaly_detection"){
    out.append(el("div","caption","Detection result"),el("div","answer",data.is_anomaly?"Anomaly flagged":"Within threshold"),
      tracks([["Anomaly score",data.score],["Decision threshold",schema.threshold]]),
      el("p","hint","Higher scores indicate more unusual observations. Bars compare the score with the fitted threshold."));return;
  }
  out.append(el("div","caption",schema.task==="clustering"?"Assigned cluster":"Predicted "+(info.target||"value")),
    el("div","answer",schema.task==="clustering"?"Cluster "+data:num(data)));
  if(info.importance){
    const items=Object.entries(info.importance.values).sort((a,b)=>b[1]-a[1]);
    out.append(el("h3","","Feature importance"),tracks(items,true),
      el("p","hint","Relative importance across the fitted model, shared by all predictions."));
  }else{
    out.append(el("h3","","Input values"),table(["Feature","Value"],Object.entries(active.input.features).map(([k,v])=>[k,v??"Training default"])));
  }
}
function render() {
  observer?.disconnect();
  const out=$("output");out.replaceChildren();
  $("modes").querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.view===mode)));
  if(!active){out.append(el("p","hint","Run the model to see its output."));return;}
  const {data,raw}=active;
  if(mode==="json")out.append(el("pre","",pretty(raw)));
  else if(mode==="table")out.append(table(["Timestamp","Prediction"],data.map(p=>[p.timestamp,p.prediction])));
  else visualize(out,data);
  changed();
}
async function run(automatic=false) {
  if(busy||!$("editor").reportValidity())return;
  busy=true;$("run").disabled=true;$("error").textContent="";
  $("run").querySelector("span").textContent="Running…";
  try {
    const input=values(),start=performance.now();
    const endpoint=ranking&&input.candidates?"/rank":info.endpoint;
    const raw=await api(endpoint,input);
    const ms=(performance.now()-start).toFixed(1);
    active={input,raw,endpoint,data:ranking?raw.items:timeSeries?raw.forecast:raw.prediction,ms,
      status:automatic?"Initial run":"Completed",time:new Date().toLocaleTimeString()};
    runs.unshift(active);if(runs.length>50)runs.pop();
    render();historyView();
    if(!automatic&&matchMedia("(max-width:780px)").matches)$("output-title").closest(".card").scrollIntoView({block:"start"});
  } catch(e) {$("error").textContent=e.message;}
  finally {
    busy=false;$("run").disabled=false;$("run").querySelector("span").textContent=ranking?"Rank items":timeSeries?"Run forecast":"Run prediction";
    for(const id of ["copy","export","code"])$(id).disabled=!active;
  }
}
$("editor").onsubmit=e=>{e.preventDefault();run();};
document.addEventListener("keydown",e=>{
  if((e.ctrlKey||e.metaKey)&&e.key==="Enter"&&!$("dialog").open&&!$("workspace").hidden&&!$("playground").hidden) {
    e.preventDefault();run();
  }
});
function historyView() {
  $("clear").disabled=!runs.length;
  $("entries").replaceChildren();
  if(!runs.length)$("entries").append(el("p","hint","No recorded runs."));
  for(const item of runs){
    const text=ranking?item.input.user_id+" · "+item.data.length+" results":timeSeries?item.data.length+(item.data.length===1?" step · ":" steps · ")+dateLabel(item.data[0].timestamp):
      typeof item.data==="object"?JSON.stringify(item.data):num(item.data);
    const preview=el("div","",el("strong","",text),el("div","minor",item.time+" · "+item.ms+" ms"));
    $("entries").append(el("div","row",preview,button("Restore",()=>{
      if(ranking){
        $("user").value=item.input.user_id;$("count").value=item.input.k;
        $("candidates").value=(item.input.candidates||[]).join("\n");
        $("seen").value=item.input.include_seen?"show":"hide";
      }else if(timeSeries){
        $("steps").value=item.input.steps;
        $("steps").dispatchEvent(new Event("input",{bubbles:true}));
      }else for(const [k,v] of Object.entries(item.input.features))byId.get(k).value=v??"";
      active=item;mode="visual";location.hash="playground";render();
    },"reset")));
  }
}
$("clear").onclick=()=>{runs.length=0;historyView();};
function details() {
  const facts=$("facts");facts.replaceChildren();
  const entries=[["Model",info.name],["Task",tasks[schema.task]],["Estimator",families[schema.estimator]||title(schema.estimator)],
    ["Revision",info.revision],["Format",info.format]];
  if(info.target)entries.push([ranking?"Weight":"Target",info.target]);
  if(ranking)entries.push(["Users",schema.users],["Items",schema.items],["User column",schema.user_column],
    ["Item column",schema.item_column],["Holdout",schema.time_column||"Seeded per user"],["Evaluation k",schema.parameters.k]);
  if(timeSeries)entries.push(["Time column",schema.time_column],["Last observation",schema.last_timestamp],
    ["Interval",intervalText()],["Horizon",schema.parameters.horizon]);
  if(schema.classes?.length)entries.push(["Labels",schema.classes.join(", ")]);
  for(const [key,value] of entries)facts.append(pair(key,value));
  facts.append(el("h3","","Evaluation"));
  for(const [k,v] of Object.entries(info.metrics))facts.append(pair(label(k),metric(k,v)));
  if(schema.features?.length)facts.append(el("h3","","Input schema"),table(["Field","Type","Default"],
    schema.features.map(k=>[k,schema.categorical.includes(k)?"Category":"Number",info.defaults[k]])));
  if(info.selection) {
    const s=info.selection;
    facts.append(el("h3","","Model comparison · "+s.options.scoring.toUpperCase()),
      table(["Candidate","Parameters","Mean score"],s.trials.map(t=>[title(t.model),
        t.params?JSON.stringify(t.params):"—",num(t.mean)])));
    const extra=el("details");extra.append(el("summary","","All fold scores"),el("pre","",pretty(s)));facts.append(extra);
  }else if(schema.parameters)facts.append(el("pre","",pretty(schema.parameters)));
}
function page() {
  const name=["history","details"].includes(location.hash.slice(1))?location.hash.slice(1):"playground";
  for(const key of ["history","details","playground"])$(key).hidden=key!==name;
  document.querySelectorAll("nav a").forEach(a=>{
    if(a.hash==="#"+name)a.setAttribute("aria-current","page");else a.removeAttribute("aria-current");
  });
  window.scrollTo(0,0);
}
window.addEventListener("hashchange",page);
function modal(title,...nodes) {
  $("dialog-title").textContent=title;$("dialog-body").replaceChildren(...nodes);$("dialog").showModal();
}
$("close").onclick=()=>$("dialog").close();
async function copy(text) {
  try {await navigator.clipboard.writeText(text);notify("Copied to clipboard");}
  catch {if($("dialog").open)$("dialog").close();modal("Select and copy",el("pre","",text));}
}
$("copy").onclick=()=>copy(pretty(active.raw));
$("code").onclick=()=>{
  const auth=token?'headers["Authorization"] = "Bearer " + os.environ["FORGE_TOKEN"]\n':"";
  const script='import json\n'+(token?'import os\n':'')+'from urllib.request import Request, urlopen\n\n'+
    'url = '+JSON.stringify(location.origin+active.endpoint)+'\n'+
    'payload = '+JSON.stringify(JSON.stringify(active.input))+'.encode("utf-8")\n'+
    'headers = {"Content-Type": "application/json"}\n'+auth+
    'with urlopen(Request(url, data=payload, headers=headers)) as response:\n    print(json.load(response))';
  modal("Python request",el("p","","Reproduce the displayed result while this local site is running."),
    el("pre","",script),el("div","actions",button("Copy code",()=>copy(script),"copy")));
};
function download(text,ext,mime) {
  const link=el("a");link.href=URL.createObjectURL(new Blob([text],{type:mime}));
  link.download=info.name+"-"+info.revision.slice(0,8)+"."+ext;link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),10000);$("dialog").close();
}
$("export").onclick=()=>{
  const options=el("div","actions");
  if(timeSeries)options.append(button("Forecast CSV",()=>download("timestamp,prediction\r\n"+
    active.data.map(x=>x.timestamp+","+x.prediction).join("\r\n")+"\r\n","csv","text/csv"),"table"));
  options.append(button("Run JSON",()=>download(pretty({model:info.name,revision:info.revision,
    request:active.input,response:active.raw}),"json","application/json"),"download"));
  modal("Export result",el("p","","Download the displayed run. JSON includes the inputs, output and model revision."),options);
};
async function init() {
  try {
    info=await api("/studio/model");schema=await api("/schema");
    ranking=["recommendation","ranking"].includes(schema.task);
    timeSeries=schema.task==="forecasting";
    $("loading").hidden=true;$("lock").hidden=true;$("workspace").hidden=false;
    const name=title(info.name);
    document.title=name+" · Forge AI";$("name").textContent=name;
    $("task").replaceChildren(icon(timeSeries?"chart":"box"),tasks[schema.task]);
    $("estimator").textContent=families[schema.estimator]||title(schema.estimator);
    $("revision").textContent=info.revision.slice(0,8);$("revision").title=info.revision;
    $("input-title").textContent=ranking?"Ranking settings":timeSeries?"Forecast settings":"Model inputs";
    $("output-title").textContent=ranking?"Top items":timeSeries?"Forecast":"Prediction";
    const modes=[["visual",timeSeries?"Chart":"Result",timeSeries?"chart":"activity"]];
    if(timeSeries)modes.push(["table","Table","table"]);
    modes.push(["json","JSON","code"]);
    $("modes").replaceChildren(...modes.map(([key,name,symbol])=>{
      const b=button(name,()=>{mode=key;render();},symbol);b.dataset.view=key;return b;
    }));
    for(const id of ["copy","code","export"])$(id).disabled=true;
    makeFields();metrics();details();historyView();page();render();await run(true);
  } catch(e) {
    if(!$("lock").hidden){$("login-error").textContent=e.message;return;}
    $("loading").hidden=false;$("workspace").hidden=true;
    $("loading").replaceChildren(el("p","error",e.message),button("Retry",init,"reset"));
  }
}
init();

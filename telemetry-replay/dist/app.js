const preferredSignals=[
  'GPU: utilization.gpu.0','GPU: power.draw.0','GPU: temperature.gpu.0','GPU: utilization.gpu.1',
  'GPU: clocks.current.graphics.0','GPU: memory.used.0','Perf:IPC.','Perf:OccupancyRatio.',
  'Memory:MemoryUtilization.','Perf:CacheUtilization.','Perf:BranchUtilization.','Perf:StallRatio.'
];
const el=id=>document.getElementById(id);
let headers=[], rows=[], channels=[], selected=[], cursor=0, timer=null, revision=0, loadId=0;
let liveReplayArmed=false;
const format=n=>Number.isFinite(n)?n.toLocaleString(undefined,{maximumFractionDigits:2}):'—';
const unit=i=>headers[i].match(/\[([^\]]+)\]$/)?.[1]||'';
function name(i){
  const raw=headers[i];
  const gpu=raw.match(/^GPU:\s*(.+)\.(\d+)\.htc-[^.[]+/);
  if(!gpu)return raw.replace(/\.htc-[^[]+/,'').replace(/\[.*$/,'');
  const labels={'utilization.gpu':'Utilization','temperature.gpu':'Temperature','power.draw':'Power draw'};
  return 'GPU '+gpu[2]+' · '+(labels[gpu[1]]||gpu[1]);
}
function parse(text){
  text=text.replace(/^\uFEFF/,'').trimEnd();
  const delimiter=text.split(/\r?\n/,1)[0].includes('\t')?'\t':',';
  const table=[];let line=[],field='',quoted=false;
  for(let i=0;i<=text.length;i++){
    const c=text[i];
    if(c==='"'){if(quoted&&text[i+1]==='"'){field+='"';i++}else quoted=!quoted}
    else if(c===undefined||(!quoted&&c==='\n')){line.push(field.trim());table.push(line);line=[];field=''}
    else if(!quoted&&c===delimiter){line.push(field.trim());field=''}
    else field+=c;
  }
  const h=table.shift();
  if(quoted||!table.length||new Set(h).size!==h.length||table.some(r=>r.length!==h.length))throw Error('Use a CSV or TSV with unique headers and one equal-width row per sample.');
  const values=table.map(r=>r.map(v=>v!==''&&Number.isFinite(Number(v))?Number(v):null));
  const ids=h.map((_,i)=>i).filter(i=>!/^Unnamed:|^timestamp$|^time_s$/i.test(h[i])&&values.some(r=>r[i]!==null));
  if(!ids.length)throw Error('The recording needs a numeric signal.');
  return [h,values,ids];
}
function stop(){clearInterval(timer);timer=null}
async function load(getText,label,previewSamples=100){
  const id=++loadId;
  try{
    const data=parse(await getText());if(id!==loadId)return;
    stop();liveReplayArmed=false;views.forEach((_,slot)=>views[slot]=defaultView());[headers,rows,channels]=data;cursor=0;revision++;
    selected=preferredSignals.map(p=>channels.find(i=>headers[i].startsWith(p))).filter(i=>i!==undefined);
    selected=[...selected,...channels.filter(i=>!selected.includes(i))].slice(0,preferredSignals.length);
    el('source').textContent=label;el('notice').textContent='';
    if(revision>1)selectChat(null);

    el('play').disabled=false;cursor=Math.min(previewSamples,rows.length);build();if(cursor<rows.length)startReplay();
  return true;
  }catch(e){if(id===loadId)el('notice').textContent=e.message;return false}
}
const ranges=new Map();
const defaultView=()=>({seconds:10,low:null,high:null});
const views=Array.from({length:preferredSignals.length},defaultView);
let activeSlot=0;
function settings(slot){
  activeSlot=slot;
  const view=views[slot];
  el('settingsTitle').textContent=name(selected[slot])+' settings';
  el('seconds').value=view.seconds;
  el('low').value=view.low??'';
  el('high').value=view.high??'';
  el('settingsError').textContent='';
  el('settings').showModal();
}
el('cancelSettings').onclick=()=>el('settings').close();
el('defaults').onclick=()=>{
  el('seconds').value=10;el('low').value='';el('high').value='';el('settingsError').textContent='';
};
el('settingsForm').onsubmit=e=>{
  e.preventDefault();
  const low=el('low').valueAsNumber,high=el('high').valueAsNumber;
  const [autoLow,autoHigh]=axisRange(selected[activeSlot]);
  if((Number.isFinite(low)?low:autoLow)>=(Number.isFinite(high)?high:autoHigh)){
    el('settingsError').textContent='Set the minimum below the maximum.';return;
  }
  views[activeSlot]={seconds:el('seconds').valueAsNumber,low:Number.isFinite(low)?low:null,high:Number.isFinite(high)?high:null};
  el('settings').close();draw();
};
function axisRange(i){
  let [lo,hi]=ranges.get(i);
  if(unit(i)==='%' && lo>=0 && hi<=100)return [0,100];
  return lo===hi?[lo-1,hi+1]:[lo,hi];
}
function build(){
  ranges.clear();
  el('charts').replaceChildren();
  for(const [slot,i] of selected.entries()){
    let min=Infinity,max=-Infinity;
    for(const row of rows){const v=row[i];if(v!==null){min=Math.min(v,min);max=Math.max(v,max)}}
    ranges.set(i,[min,max]);
    const box=document.createElement('article');box.className='chart';
    box.innerHTML='<div class="readout"><b></b><output></output></div><canvas aria-hidden="true"></canvas>';
    const gear=document.createElement('button');gear.type='button';gear.className='gear';
    gear.textContent='⚙';gear.setAttribute('aria-label','Chart settings for '+name(i));gear.title='Chart settings';
    gear.onclick=()=>settings(slot);box.append(gear);
    box.querySelector('b').textContent=name(i);box.querySelector('b').title=headers[i];
    const label=document.createElement('div');label.className='channel-control';
    const caption=document.createElement('small');caption.textContent='Channel';
    const picker=document.createElement('button');picker.className='channel-trigger';
    picker.textContent=name(i);picker.setAttribute('aria-haspopup','dialog');
    picker.onclick=()=>openChannels(slot,picker);
    label.append(caption,picker);box.append(label);el('charts').append(box);
  }
  if(!selected.length)el('charts').textContent='Select a channel to see its trace.';
  draw();
}
let channelSlot=0;
let channelAnchor=null;
function positionChannelMenu(){
  const dialog=el('channelsDialog');
  if(!dialog.open||!channelAnchor)return;
  const rect=channelAnchor.getBoundingClientRect();
  if(rect.bottom<=0||rect.top>=innerHeight){dialog.close();return}
  const gap=4,margin=8;
  const below=innerHeight-rect.bottom-gap-margin,above=rect.top-gap-margin;
  const aboveTrigger=below<dialog.offsetHeight && above>below;
  dialog.style.left=Math.max(margin,Math.min(rect.left,innerWidth-dialog.offsetWidth-margin))+'px';
  dialog.style.top=(aboveTrigger?rect.top-gap-dialog.offsetHeight:rect.bottom+gap)+'px';
}
window.addEventListener('scroll',positionChannelMenu,{passive:true});
window.addEventListener('resize',positionChannelMenu);
el('channelsDialog').addEventListener('close',()=>{channelAnchor=null});
function openChannels(slot,trigger){
  channelSlot=slot;channelAnchor=trigger;
  const dialog=el('channelsDialog');
  dialog.style.setProperty('--menu-accent',getComputedStyle(trigger).getPropertyValue('--tint'));
  el('findChannel').value='';renderChannels();dialog.showModal();
  el('findChannel').focus({preventScroll:true});positionChannelMenu();
}
const gpuGroupNames={
  pcie:'PCIe', ecc:'ECC errors', protected_memory:'Protected memory', retired_pages:'Retired pages'
};
function gpuGroupName(metric){
  const key=metric.split('.')[0];
  return gpuGroupNames[key]??(key.charAt(0).toUpperCase()+key.slice(1).replaceAll('_',' '));
}
function channelPath(i){
  const raw=headers[i], prefix=raw.split(':')[0], metric=raw.slice(prefix.length+1).trim();
  if(prefix==='GPU'){
    const device=metric.match(/\.(\d+)\.htc-/)?.[1];
    return ['GPU',device===undefined?'Device metrics':'GPU '+device,gpuGroupName(metric)];
  }
  if(prefix==='Turbostat')return ['CPU','Turbostat',metric.split('.')[0]];
  if(prefix==='CPU'||raw.startsWith('AverageCPUUtilization'))return ['CPU','Utilization'];
  if(prefix==='Perf')return ['CPU','Performance counters'];
  if(prefix.startsWith('Network'))return ['Network',({NetworkInterStat_diff:'Interfaces',NetworkProtocolCounts:'Protocols',NetworkTCPRetrans_diff:'TCP retransmissions'})[prefix]||prefix];
  if(prefix==='Memory'||prefix==='Storage')return [prefix];
  return [raw.includes(':')?prefix:'Other signals'];
}
function renderChannels(){
  const search=el('findChannel').value.toLowerCase().trim();
  const list=el('channelList');list.replaceChildren();
  const groups=new Map();
  let count=0;
  for(const i of channels){
    const path=channelPath(i);
    if(!(path.join(' ')+' '+name(i)+' '+headers[i]).toLowerCase().includes(search))continue;
    count++;
    let parent=list;
    for(let level=0;level<path.length;level++){
      const key=JSON.stringify(path.slice(0,level+1));
      if(!groups.has(key)){
        const group=document.createElement('details'),summary=document.createElement('summary');
        const title=document.createElement('span'),total=document.createElement('small');
        title.textContent=path[level];summary.append(title,total);group.append(summary);parent.append(group);
        group.open=Boolean(search);groups.set(key,{group,total,count:0});
      }
      const entry=groups.get(key);entry.count++;parent=entry.group;
    }
    const button=document.createElement('button');
    button.type='button';button.setAttribute('aria-pressed',String(i===selected[channelSlot]));
    const title=document.createElement('span'),detail=document.createElement('small');
    title.textContent=name(i);detail.textContent=unit(i)||'value';button.append(title,detail);
    button.title=headers[i];
    button.onclick=()=>{
      selected[channelSlot]=i;views[channelSlot].low=null;views[channelSlot].high=null;
      el('channelsDialog').close();build();document.querySelectorAll('.channel-trigger')[channelSlot].focus();
    };parent.append(button);
  }
  for(const entry of groups.values())entry.total.textContent=entry.count;
  if(!count)list.textContent='No matching channels.';
  list.scrollTop=0;
}
el('findChannel').oninput=renderChannels;
el('closeChannels').onclick=()=>el('channelsDialog').close();
el('channelsDialog').onclick=e=>{if(e.target===e.currentTarget){const r=e.currentTarget.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)e.currentTarget.close()}};
function draw(){
  const preview=!cursor;
  el('state').textContent=preview?'Recording preview':timer?'Replaying':cursor===rows.length?'Replay complete':'Paused';
  el('play').textContent=timer?'Pause':!cursor?'Start simulation':cursor===rows.length?'Replay again':'Resume';
  el('clock').textContent=(cursor/10).toFixed(1)+' / '+(rows.length/10).toFixed(1)+' s';
  el('progress').style.width=(100*cursor/rows.length)+'%';
  if(!el('telemetry').open)return;
  [...el('charts').querySelectorAll('article')].forEach((box,j)=>{
    const view=views[j],span=view.seconds*10;
    const end=preview?Math.min(rows.length,span+1):cursor;
    const leftIndex=end-1-span,start=Math.max(0,leftIndex);
    const i=selected[j], values=rows.slice(start,end).map(r=>r[i]);
    box.querySelector('output').textContent=format(values.at(-1))+' '+unit(i);
    box.querySelector('output').setAttribute('aria-live','off');
    const canvas=box.querySelector('canvas'), w=canvas.clientWidth, h=canvas.clientHeight;
    if(!w || !h) return;
    const ratio=devicePixelRatio;
    if(canvas.width!==Math.round(w*ratio)||canvas.height!==Math.round(h*ratio)){
      canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);
    }
    const ctx=canvas.getContext('2d'), theme=getComputedStyle(canvas);
    ctx.setTransform(ratio,0,0,ratio,0,0);ctx.clearRect(0,0,w,h);
    const [autoLow,autoHigh]=axisRange(i),lo=view.low??autoLow,hi=view.high??autoHigh;
    const left=50,right=w-10,top=12,bottom=h-25;
    ctx.font='12px Consolas, monospace';ctx.fillStyle=theme.getPropertyValue('--muted');ctx.lineWidth=1;
    function grid(x1,y1,x2,y2,major){
      ctx.strokeStyle=major?'#363847':'#222430';
      ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);ctx.stroke();
    }
    ctx.textAlign='right';
    for(let tick=0;tick<=8;tick++){
      const f=tick/8,y=top+f*(bottom-top);
      grid(left,y,right,y,tick%2===0);
      if(tick%2===0)ctx.fillText(format(hi-f*(hi-lo)),left-6,y+4,left-8);
    }
    const columns=w>300?12:8;
    for(let tick=0;tick<=columns;tick++){
      const f=tick/columns,x=left+f*(right-left);
      grid(x,top,x,bottom,tick%2===0);
    }
    const plotWidth=right-left;
    const ticks=Array.from({length:5},(_,tick)=>({
      x:left+tick*plotWidth/4,text:format((tick/4-1)*view.seconds)+' s'
    }));
    ctx.textAlign='center';
    ctx.font='11px Consolas, monospace';
    // Center labels on their ticks; reserve half a label at each outer edge.
    const spacing=plotWidth/4;
    const widest=Math.max(...ticks.map(t=>ctx.measureText(t.text).width));
    const fontSize=Math.min(11,Math.max(8,Math.floor(11*(spacing-4)/widest)));
    ctx.font=fontSize+'px Consolas, monospace';
    for(const tick of ticks){
      const width=Math.min(ctx.measureText(tick.text).width,spacing-3);
      const x=Math.min(w-width/2-1,Math.max(width/2+1,tick.x));
      ctx.fillText(tick.text,x,h-7,width);
    }
    ctx.save();ctx.beginPath();ctx.rect(left-1,top-1,right-left+4,bottom-top+2);ctx.clip();
    ctx.strokeStyle=theme.getPropertyValue(['--signal','--power','--temp'][j%3]);ctx.lineWidth=2.2;
    ctx.beginPath();let gap=true;
    values.forEach((v,k)=>{if(v===null){gap=true;return}const x=left+(start+k-leftIndex)/span*(right-left),y=bottom-(v-lo)/(hi-lo)*(bottom-top);if(gap)ctx.moveTo(x,y);ctx.lineTo(x+.15,y);gap=false});ctx.stroke();
    const latest=values.at(-1);
    if(latest!==null){
      const y=bottom-(latest-lo)/(hi-lo)*(bottom-top);
      ctx.fillStyle=ctx.strokeStyle;ctx.beginPath();ctx.arc(right,y,3,0,2*Math.PI);ctx.fill();
    }
    ctx.restore();
  });
}
function startReplay(){
  stop();
  timer=setInterval(()=>{
    cursor++;
    if(cursor>=rows.length)stop();
    draw();
    // At 15 seconds of slowed playback, the first utilization drop is visible.
    if(liveReplayArmed&&cursor>=150){
      liveReplayArmed=false;
      askReplayQuestion();
    }
  },100);
  draw();
}
el('play').onclick=()=>{
  if(timer){stop();draw();return}
  if(cursor===rows.length)cursor=0;
  startReplay();
};
el('reset').onclick=()=>{liveReplayArmed=false;stop();cursor=0;draw()};
el('upload').onclick=()=>el('file').click();el('file').onchange=async e=>{
  const f=e.target.files[0];if(!f)return;
  e.target.value='';
  if(await load(()=>f.text(),f.name)){el('datasetNotice').textContent='';location.hash='chat';el('telemetry').open=true}
  else el('datasetNotice').textContent=el('notice').textContent;
};
const historyKey='dr-gpu-conversations-v1';
let chats=[],activeChat=null;
const waiting=new Set();
try{
  const saved=JSON.parse(localStorage.getItem(historyKey)||'{}');
  if(Array.isArray(saved.chats))chats=saved.chats.filter(c=>typeof c?.id==='string'&&Array.isArray(c.messages)&&c.messages.every(m=>typeof m.body==='string'&&typeof m.author==='string'));
  activeChat=chats.find(c=>c.id===saved.active)?.id??null;
}catch{el('notice').textContent='History available in this tab'}
function saveChats(){
  try{localStorage.setItem(historyKey,JSON.stringify({chats,active:activeChat}))}
  catch{el('notice').textContent='History available in this tab'}
}
function renderSidebar(){
  const list=el('conversationList');list.replaceChildren();
  for(const chat of chats){
    const btn=document.createElement('button');btn.type='button';
    btn.textContent=chat.messages[0]?.body||'New chat';btn.title=btn.textContent;
    if(chat.id===activeChat)btn.setAttribute('aria-current','true');
    btn.onclick=()=>{location.hash='chat';selectChat(chat.id)};
    const row=document.createElement('div');row.className='history-row';
    const remove=document.createElement('button');remove.type='button';remove.className='remove-chat';
    remove.title='Delete chat';remove.setAttribute('aria-label','Delete chat: '+btn.textContent);
    remove.innerHTML='<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><path d="M4 7h16M9 7V4h6v3M6.5 7l1 13h9l1-13M10 10v7m4-7v7"/></svg>';
    remove.onclick=()=>{
      pendingDeletion=chat.id;
      el('deleteDetail').textContent='This removes the conversation and its messages from this device: '+btn.textContent;
      el('deleteDialog').showModal();
    };
    row.append(btn,remove);list.append(row);
  }
  if(!chats.length)list.textContent='No conversations yet';
}
let pendingDeletion=null;
el('cancelDelete').onclick=()=>el('deleteDialog').close();
el('deleteDialog').onclose=()=>{pendingDeletion=null};
el('confirmDelete').onclick=()=>{
  const id=pendingDeletion;
  if(!id)return;
  chats=chats.filter(chat=>chat.id!==id);
  el('deleteDialog').close();
  if(activeChat===id)selectChat(null);else{renderSidebar();saveChats()}
  el('newChat').focus();
};
function selectChat(id){
  activeChat=id;el('thread').replaceChildren();
  const chat=chats.find(c=>c.id===id);
  for(const m of chat?.messages??[])message(m.author,m.body,m.caption);
  el('feedback').textContent=waiting.has(id)?'Reading the telemetry...':'';
  el('send').disabled=waiting.has(id);el('question').value='';el('question').style.height='';
  if(innerWidth<=720)setSidebar(false);
  renderSidebar();saveChats();
}
function addTurn(chat,author,body,caption='',failed=false){
  if(!chats.includes(chat))return;
  chat.messages.push({author,body,caption,failed});saveChats();
  if(chat.id===activeChat){
    message(author,body,caption);
    el('thread').scrollTop=el('thread').scrollHeight;
  }
  renderSidebar();
}
new ResizeObserver(([entry])=>{
  document.documentElement.style.setProperty('--dock-height',Math.ceil(entry.target.getBoundingClientRect().height)+'px');
}).observe(el('composerDock'));
el('newChat').onclick=()=>{location.hash='chat';selectChat(null);el('question').focus()};
const narrowScreen=matchMedia('(max-width:720px)');
el('assistantHistory').append(el('sidebar'));
const assistantHeading=document.querySelector('.assistant-heading');
const assistantActions=document.createElement('div');
assistantActions.className='assistant-actions';
assistantActions.append(el('showHistory'),el('preferences'),el('assistantClose'));
assistantHeading.append(assistantActions);
el('showHistory').textContent='History';
el('showHistory').setAttribute('aria-controls','assistantHistory');
el('question').placeholder='Ask about this recording…';
function setSidebar(open){
  document.body.classList.toggle('rail-hidden',!open);
  el('assistantHistory').hidden=!open;
  el('showHistory').setAttribute('aria-expanded',String(open));
  const label=open?'Hide conversation history':'Show conversation history';
  el('showHistory').setAttribute('aria-label',label);el('showHistory').title=label;
}
setSidebar(false);
narrowScreen.onchange=()=>setSidebar(false);
el('showHistory').onclick=()=>setSidebar(document.body.classList.contains('rail-hidden'));
function setAssistant(open){
  el('assistantPanel').hidden=!open;
  el('assistantToggle').setAttribute('aria-expanded',String(open));
  if(!open){setSidebar(false);el('assistantToggle').focus()}
  else el('question').focus();
}
el('assistantToggle').onclick=()=>setAssistant(el('assistantPanel').hidden);
el('assistantClose').onclick=()=>setAssistant(false);
function route(){
  const datasets=location.hash==='#datasets';
  el('chatPage').hidden=datasets;el('datasetPage').hidden=!datasets;
  if(datasets){el('assistantPanel').hidden=true;el('assistantToggle').setAttribute('aria-expanded','false');setSidebar(false)}
  document.title=datasets?'Datasets | Dr. GPU':'Dr. GPU';
  if(datasets)el('datasetPage').querySelector('h1').focus();
  window.scrollTo(0,0);
}
window.addEventListener('hashchange',route);route();
el('preferences').onclick=()=>el('prefs').showModal();
el('closePrefs').onclick=()=>el('prefs').close();
el('prefsDatasets').onclick=()=>el('prefs').close();
for(const id of ['glowPref','glassPref','enterPref']){
  const input=el(id);
  input.checked=true;
  try{input.checked=localStorage.getItem('dr-gpu-'+id)!=='off'}catch{}
  input.onchange=()=>{
    if(id==='glowPref'){document.body.classList.toggle('ambient',input.checked);el('glowAmount').disabled=!input.checked}
    if(id==='glassPref')document.body.classList.toggle('glass',input.checked);
    try{localStorage.setItem('dr-gpu-'+id,input.checked?'on':'off')}catch{}
  };
}
document.body.classList.toggle('ambient',el('glowPref').checked);
document.body.classList.toggle('glass',el('glassPref').checked);
const glowAmount=el('glowAmount');
try{const saved=Number(localStorage.getItem('dr-gpu-glowAmount'));if(saved>=1&&saved<=5)glowAmount.value=saved}catch{}
function setGlowAmount(){
  document.documentElement.style.setProperty('--ink-density',Number(glowAmount.value)*0.035);
  el('glowValue').textContent=glowAmount.value+' / 5';
}
glowAmount.disabled=!el('glowPref').checked;setGlowAmount();
glowAmount.oninput=()=>{setGlowAmount();try{localStorage.setItem('dr-gpu-glowAmount',glowAmount.value)}catch{}};
el('telemetry').ontoggle=()=>{if(rows.length)draw()};
selectChat(null);
function message(author,body,caption){
  const item=document.createElement('article');
  item.className=author==='You'?'user-message':'model-message';
  const speaker=document.createElement('strong'), content=document.createElement('p');
  const diagnosis=author!=='You'&&caption==='Live H100 · factual-LoRA';
  speaker.textContent=diagnosis?'Recommended check':author;
  if(diagnosis){
    item.classList.add('diagnosis-message');
    const [recommendation,evidence]=body.split(/(?<=\.)\s+/,2);
    content.textContent=recommendation;
    item.append(speaker,content);
    const remainder=body.slice(recommendation.length).trim();
    if(evidence&&remainder){
      const detail=document.createElement('p');
      detail.className='diagnosis-evidence';
      detail.textContent=remainder;
      item.append(detail);
    }
  }else{
    content.textContent=body;
    item.append(speaker,content);
  }
  if(caption){const stamp=document.createElement('small');stamp.textContent=caption.replace(/ [?/](?= samples \d+ to \d+$)/,' \u00b7');item.append(stamp)}
  el('thread').append(item);
  return item;
}
document.querySelectorAll('#prompts button').forEach(button=>{
  button.onclick=()=>{el('question').value=button.textContent;el('question').focus()};
});
el('question').oninput=()=>{const field=el('question');field.style.height='auto';field.style.height=Math.min(160,field.scrollHeight)+'px'};
el('question').onkeydown=e=>{
  if(el('enterPref').checked&&e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();if(!el('send').disabled)el('composer').requestSubmit()}
};
el('composer').onsubmit=async e=>{
  e.preventDefault();
  const end=cursor,question=el('question').value.trim();
  if(!question||el('send').disabled)return;
  if(end<24){el('feedback').textContent='Play at least 2.4 seconds of the recording before asking a question.';return}
  const windowRows=rows.slice(Math.max(0,end-256),end);
  const features=[...new Set(selected)].map(i=>({name:headers[i],values:windowRows.map(row=>row[i])}));
  if(!features.length){el('feedback').textContent='Select a chart channel before asking a question.';return}
  let chat=chats.find(c=>c.id===activeChat);
  if(!chat){chat={id:crypto.randomUUID(),messages:[]};chats.unshift(chat);activeChat=chat.id}
  const history=chat.messages.filter(m=>!m.failed).slice(-6).map(m=>m.author+': '+m.body);
  waiting.add(chat.id);
  addTurn(chat,'You',question,el('source').textContent+' \u00b7 samples '+(end-windowRows.length+1)+' to '+end);
  el('question').value='';el('question').style.height='';el('send').disabled=true;el('feedback').textContent='Reading the telemetry...';
  try{
    const response=await fetch('/infer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question,features,history}),signal:AbortSignal.timeout(180000)});
    const data=await readInferenceResponse(response);
    addTurn(chat,'Dr. GPU',data.answer);
  }catch(err){addTurn(chat,'Dr. GPU',err.message,'',true)}
  finally{waiting.delete(chat.id);if(chat.id===activeChat){el('feedback').textContent='';el('send').disabled=false}}
};
window.addEventListener('resize',()=>{if(rows.length)draw()});
async function readInferenceResponse(response){
  if(!response.headers.get('content-type')?.includes('application/json')){
    throw Error(`The inference server returned HTTP ${response.status} instead of an answer. Open Dr. GPU through the H100 tunnel and try again.`);
  }
  const data=await response.json();
  if(!response.ok||!data.answer)throw Error(data.error||'The inference server did not return an answer.');
  return data;
}
const demoButton=document.createElement('button');
demoButton.type='button';
demoButton.textContent='Live Replay';
el('assistantToggle').after(demoButton);
demoButton.style.cssText='position:fixed;right:24px;bottom:82px;z-index:8';
demoButton.onclick=async()=>{
  selectChat(null);
  if(!el('assistantPanel').hidden)setAssistant(false);
  if(await loadDemo())liveReplayArmed=true;
};
async function askReplayQuestion(){
  setAssistant(true);
  demoButton.disabled=true;
  const question='What should the operator check next?';
  let chat=chats.find(c=>c.id===activeChat);
  if(!chat){chat={id:crypto.randomUUID(),messages:[]};chats.unshift(chat);activeChat=chat.id}
  addTurn(chat,'You',question,'ViT-L · original 64 samples · 6.4 s');
  el('feedback').textContent='Running factual-LoRA on the H100…';
  try{
    const response=await fetch('/demo/q6',{method:'POST',signal:AbortSignal.timeout(180000)});
    const result=await readInferenceResponse(response);
    addTurn(chat,'Dr. GPU',result.answer,'Live H100 · factual-LoRA');
  }catch(error){
    addTurn(chat,'Dr. GPU',error.message,'',true);
  }finally{
    demoButton.disabled=false;
    if(chat.id===activeChat)el('feedback').textContent='';
  }
}
function loadDemo(){
  return load(async()=>{const r=await fetch('reveal-vitl-q6-60s.tsv');if(!r.ok)throw Error('Upload a CSV or TSV to begin.');return r.text()},'Reveal ViT-L Q6 | 756 signals | 60 s replay',1);
}
loadDemo();

const $ = s => document.querySelector(s);
const icons = {
  folder:'M3 5h7l2 3h9v12H3ZM3 11h18',
  save:'M4 3h12l5 5v13H3V3zM8 3v6h8V3M7 21v-8h10v8',
  edit:'M4 16L17 3l4 4L8 20l-5 1zM14 6l4 4',
  trash:'M3 6h18M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7',
  upload:'M12 16V3m-5 5 5-5 5 5M3 15v5h18v-5',
  download:'M12 3v13m-5-5 5 5 5-5M3 16v5h18v-5',
  camera:'M4 5h10q2 0 2 2v10q0 2-2 2H4q-2 0-2-2V7q0-2 2-2M16 10l6-4v12l-6-4',
  replay:'M4 6v5h5M4 11a8.5 8.5 0 1 1 1 6M11 9l5 3-5 3Z',
  chart:'M4 20V9m7 11V4m7 16v-7M2 20h20',
  full:'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
  film:'M3 4h18v16H3zM7 4v16M17 4v16M3 9h4m10 0h4M3 15h4m10 0h4',
  mute:'M11 4L5 9H2v6h3l6 5zM16 9l6 6m0-6-6 6',
  sound:'M11 4L5 9H2v6h3l6 5zM15 9q3 3 0 6m3-9q6 6 0 12',
  reset:'M3 4v6h6M3 10a9 9 0 1 1 2 8', file:'M5 2h9l5 5v15H5zM14 2v6h5M8 12h8m-8 4h6',
  play:'M7 4l13 8-13 8Z',pause:'M7 5h3v14H7zM15 5h3v14h-3z',stop:'M5 5h14v14H5Z',
  back:'M4 3v6h6M4 9a9 9 0 1 1 0 7M14 9h-4v3h2a2 2 0 1 1-2 3',
  next:'M20 3v6h-6m6 0a9 9 0 1 0 0 7M14 9h-4v3h2a2 2 0 1 1-2 3',
  scan:'M3 8V4h5m8 0h5v4m0 8v4h-5M8 20H3v-4M2 12h20M9 9h.1M15 9h.1M9 15q3 3 6 0',
  history:'M3 4v6h6M3 10a9 9 0 1 1 2 8M12 7v5l4 2',
  pulse:'M2 12h5l3-9 4 18 3-9h5',pointer:'M5 3l16 9-7 2-3 7Z',
  eye:'M2 12Q12-3 22 12Q12 27 2 12ZM15 12a3 3 0 1 1-6 0 3 3 0 0 1 6 0',
  mouth:'M2 12Q8 6 12 9Q16 6 22 12Q12 23 2 12ZM3 12q9 2 18 0',
  angle:'M4 19h17M4 19L16 4M12 10q5 4 5 9',chev:'M9 6l6 6-6 6'
};
const icon = k => '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="'+icons[k]+'"/></svg>';
document.querySelectorAll('[data-icon]').forEach(el=>el.insertAdjacentHTML('afterbegin',icon(el.dataset.icon)));
const video=$('video'), choice=$('#choice'), filter=$('#filter'), chart=$('#chart');
const fmt=(v,n=2)=>v==null||!Number.isFinite(v)?'—':v.toLocaleString('fr-FR',{minimumFractionDigits:n,maximumFractionDigits:n});
const clock=t=>[Math.floor(t/60),Math.floor(t%60)].map(x=>String(x).padStart(2,'0')).join(':');
const colors=['#ccd7e2','#f2bb43','#ee7540','#df505d'];
const names={longue:'Fermeture prolongée',lent:'Clignement lent',clignement:'Clignement',baillement:'Bâillement',hochement:'Hochement de tête'};
const titles={direct:'Surveillance en direct',relecture:'Relecture des alertes',evaluation:'Évaluation des performances'};
const kindName=reason=>reason.replaceAll('tete','tête').replaceAll('baillement','bâillement')
  .replace('Baillement prolonge','Bâillement prolongé').replace('prononce','prononcé').replace('modere','modéré')
  .replace(' / fatigue oculaire','').replace('1.0 s','1 s').replace('2.0 s','2 s');
const statusName=['Éveillé','Vigilance','Alerte','Danger'];
const metrics=$('#metrics');
let view,clip,historyRows=[],liveEvents=[],items=[],activeButton,frameId,annotated=false;
let pendingEvent=null;
let stream,liveTime=0,liveThreshold=null,previousLevel=null,resetCamera=false,lastTone=0;
let sound=false,audio;
const online=location.protocol==='http:';
const clips=[...dashboard.clips];
let lastRecording=null,finishing=false,upload=null;
clips.forEach((d,i)=>choice.add(new Option(d.name,i)));
$('#import').hidden=!online;
$('#file').onchange=importVideo;
$('#import').onclick=()=>$('#file').click();
$('#cancel').onclick=()=>{if(upload)upload.abort();else $('#feedback').hidden=true};
$('#last').onclick=()=>openSession(lastRecording);
$('#loupe').onclick=()=>{
  const show=$('#loupe').getAttribute('aria-pressed')!=='true';
  $('#loupe').setAttribute('aria-pressed',show);
  update();
};
function status(level,description){
  $('#badge').textContent=level==null?description:'N'+level+' · '+(level?kindName(description):statusName[0]);
  $('#badge').style.setProperty('--led',level==null?'#acbbcd':level?colors[level]:'#42e5ac');
}
function setMetrics(labels){
  metrics.innerHTML=labels.map(([k,label])=>'<div class="metric"><span>'+icon(k)+label+'</span><b>—</b></div>').join('');
}
function setValues(values){
  values.forEach((v,i)=>metrics.children[i].lastElementChild.textContent=v);
}
function alertItems(d){
  if(d.alerts)return d.alerts.map(a=>({...a,title:kindName(a.title)}));
  const result=[];
  let last=0;
  for(const r of d.rows){
    if(r[4]>last)result.push({t:r[0],level:r[4],title:kindName(r[6])});
    last=r[4];
  }
  return result;
}
function list(){
  const live=view==='direct';
  if(live) items=liveEvents;
  else if(filter.value==='alerts')items=alertItems(clip).filter(e=>!$('#levelFilter').value||e.level===Number($('#levelFilter').value));
  else items=clip.events.filter(e=>filter.value==='all'||filter.value===e.type)
    .map(e=>({t:e.debut_s,title:names[e.type],level:e.niveau,ms:e.duree_ms}));
  $('#levelFilter').hidden=filter.value!=='alerts';
  const box=$('#events');
  box.replaceChildren();
  $('#count').textContent=items.length;
  items.forEach(e=>{
    const row=document.createElement(live?'div':'button');
    row.className='event';
    const badge=document.createElement('span');
    badge.className='chip n'+e.level;
    badge.textContent=e.level==null?'—':'N'+e.level;
    const label=document.createElement('span');
    label.textContent=e.title;
    const detail=document.createElement('small');
    detail.textContent=e.ms!=null?fmt(e.ms,0)+' ms':e.level==null?'Suivi indisponible':statusName[e.level];
    label.append(detail);
    const time=document.createElement('time');
    time.textContent=clock(e.t)+(live||clip.id?'.'+String(Math.floor(e.t*100)%100).padStart(2,'0'):'');
    row.append(badge,label,time);
    if(!live){
      row.insertAdjacentHTML('beforeend',icon('chev'));
      row.onclick=()=>{
        if(clip.id){
          video.pause();
          seek(e.t+.0005);
          highlight(row);
          return;
        }
        seek(Math.max(0,e.t-1));
        pendingEvent=e.t;
        highlight(row);
        video.play().catch(()=>{});
      };
    }
    box.append(row);
  });
  if(!items.length)box.innerHTML='<p class="empty">'+(live?'Les alertes de la session apparaîtront ici.':'Aucun événement pour ce filtre.')+'</p>';
  box.scrollTop=0;
}
function highlight(row){
  if(row===activeButton)return;
  activeButton?.classList.remove('active');
  activeButton=row;
  row?.classList.add('active');
  if(row){
    const box=$('#events'),bounds=box.getBoundingClientRect(),item=row.getBoundingClientRect();
    if(item.top<bounds.top||item.bottom>bounds.bottom)
      box.scrollTop+=item.top-bounds.top-(bounds.height-item.height)/2;
  }
}
function rowAt(rows,t){
  let lo=0, hi=rows.length;
  while(lo<hi){
    const mid=(lo+hi)>>1;
    if(rows[mid][0]<=t)lo=mid+1;else hi=mid;
  }
  return rows[lo-1];
}
function update(){
  if(view!=='relecture')return;
  const t=video.currentTime, r=rowAt(clip.rows,t);
  if(!r||(r[4]==null&&r[1]!=null))status(null,'Calibration');
  else if(r[1]==null)status(null,'Suivi indisponible');
  else status(r[4],r[6]);
  const i=7+Number($('#display').value);
  $('#old').textContent=r?.[i]==null?'—':'N'+r[i];
  $('#new').textContent=r?.[i+1]==null?'—':'N'+r[i+1];
  if(clip.id){
    setValues([fmt(r?.[11],3),fmt(r?.[12],3),fmt(r?.[2]),r?.[14]==null?'—':fmt(r[14])+' s']);
  }else{
    setValues([fmt(r?.[1],3),fmt(r?.[2]),r?.[3]==null?'—':fmt(r[3],1)+'°',r?.[5]==null?'—':fmt(r[5]*100,1)+' %']);
  }
  drawEyes(clip.id?r?.[15]:clip.eyes?.[Math.min(clip.eyes.length-1,Math.floor(t*clip.fps))]);
  $('#stamp').textContent=fmt(t,3)+' s';
  $('#clock').textContent=clock(t)+' / '+clock(Math.round(clip.seconds));
  $('#scrub').value=t;
  $('#scrub').style.setProperty('--progress',100*t/clip.seconds+'%');
  const idx=items.findLastIndex(e=>e.t<=t);
  if(pendingEvent==null||t>=pendingEvent){
    pendingEvent=null;
    highlight(idx>=0?$('#events').children[idx]:null);
  }
  draw();
}
function loadMovie(t=0,resume=false){
  video.pause();
  $('#zoom').hidden=true;
  $('#stage').classList.toggle('marked',annotated||!clip.clean);
  $('#mesh').hidden=!clip.clean;
  $('#mesh').setAttribute('aria-pressed',annotated);
  $('#empty').hidden=true;
  video.src=annotated||!clip.clean?clip.src:clip.clean;
  video.onloadedmetadata=()=>{
    video.currentTime=t;
    video.playbackRate=Number($('#rate').value);
    if(resume)video.play().catch(()=>{});
    update();
  };
}
let selection=0;
async function select(t=0,editor=false){
  const ticket=++selection;
  const next=clips[Number(choice.value)];
  const loading=$('#sessionLoading');
  loading.hidden=true;
  $('#monitor').inert=false;
  if(!next.rows){
    video.pause();
    loading.textContent='Ouverture de '+next.name+'…';
    loading.hidden=false;
    $('#monitor').inert=true;
    try{
      const response=await fetch('/sessions/'+next.id+'/session.json');
      if(!response.ok)throw Error();
      const data=await response.json();
      if(ticket!==selection)return;
      if(data.id!==next.id||!data.rows?.length||!data.summary)throw Error();
      Object.assign(next,data);
      loading.hidden=true;
    }catch{
      if(ticket!==selection)return;
      choice.value=String(clips.indexOf(clip));
      loading.textContent='Lecture impossible. Vérifiez les fichiers de cette sauvegarde.';
      return;
    }finally{
      if(ticket===selection)$('#monitor').inert=false;
    }
  }
  pendingEvent=null;
  clip=next;
  loadReview();
  showSession();
  $('#scrub').max=clip.seconds;
  $('#fps').textContent=fmt(clip.fps,0)+' FPS';
  filter.value='alerts';
  $('#levelFilter').value='';
  highlight(null);
  loadMovie(t);
  list();
  update();
  if(editor)reviewMode(true);
}
function seek(t){
  pendingEvent=null;
  video.currentTime=Math.max(0,Math.min(t,clip.seconds));
  highlight(null);
  update();
}
function toggle(){if(video.paused)video.play().catch(()=>{});else video.pause()}
function tick(){
  update();
  if(!video.paused)frameId=requestAnimationFrame(tick);
}
video.onplay=()=>{
  $('#play').innerHTML=icon('pause');
  $('#play').setAttribute('aria-label','Pause');
  cancelAnimationFrame(frameId);
  tick();
};
video.onpause=()=>{
  $('#play').innerHTML=icon('play');
  $('#play').setAttribute('aria-label','Lecture');
  cancelAnimationFrame(frameId);
  update();
};
video.onseeked=update;
video.onerror=()=>{if(view==='relecture')placeholder('Vidéo indisponible',clip.id?'Vérifiez le serveur ou importez à nouveau votre vidéo.':'Relancez python demo.py pour générer les vidéos.')};
video.onloadeddata=update;
$('#play').onclick=video.onclick=toggle;
$('#back').onclick=()=>seek(video.currentTime-5);
$('#next').onclick=()=>seek(video.currentTime+5);
$('#rate').onchange=e=>video.playbackRate=Number(e.target.value);
$('#mesh').onclick=()=>{annotated=!annotated;loadMovie(video.currentTime,!video.paused)};
$('#scrub').oninput=e=>seek(Number(e.target.value));
$('#display').onchange=update;
choice.onchange=()=>select();
filter.onchange=$('#levelFilter').onchange=()=>{pendingEvent=null;highlight(null);list();update()};
const example=dashboard.clips.findIndex(c=>c.rows.some(r=>r[4]===2&&r[10]===2));
$('#focus').hidden=example<0;
$('#focus').onclick=()=>{
  choice.value=example;
  select(dashboard.clips[example].rows.find(r=>r[4]===2&&r[10]===2)[0]+.01);
};
function fullscreen(el){
  if(document.fullscreenElement)document.exitFullscreen();
  else el.requestFullscreen().catch(()=>{});
}
$('#expand').onclick=()=>fullscreen($('#stage'));
$('#full').onclick=()=>fullscreen(document.documentElement);
function draw(){
  if(view==='evaluation')return;
  const live=view==='direct', rows=live?historyRows:clip.rows;
  const now=live?liveTime:video.currentTime;
  const threshold=live?liveThreshold:clip.id?rowAt(rows,now)?.[13]:clip.threshold;
  $('#limit').textContent='Seuil '+fmt(threshold,3);
  const w=chart.clientWidth,h=chart.clientHeight,scale=devicePixelRatio||1;
  if(!w)return;
  if(chart.width!==Math.round(w*scale)||chart.height!==Math.round(h*scale)){
    chart.width=w*scale;chart.height=h*scale;
  }
  const ctx=chart.getContext('2d');
  ctx.setTransform(scale,0,0,scale,0,0);
  ctx.clearRect(0,0,w,h);
  const end=live?Math.max(now,30):clip.seconds, start=live?end-30:0;
  const x=t=>41+(t-start)/(end-start)*(w-59);
  const maxEAR=rows.reduce((v,r)=>Math.max(v,r[11]||0,r[12]||0),.5);
  const scaleY=Math.ceil(maxEAR*10)/10;
  const y=v=>h-44-Math.max(0,v)*(h-54)/scaleY;
  ctx.font='12px Segoe UI';ctx.fillStyle='#63758b';ctx.textAlign='right';
  for(let i=0;i<=scaleY*10;i+=scaleY>.5?2:1){
    const v=i/10;
    ctx.fillText(fmt(v,1),30,y(v)+4);
    ctx.strokeStyle='#e8edf2';ctx.beginPath();ctx.moveTo(41,y(v));ctx.lineTo(w-18,y(v));ctx.stroke();
  }
  ctx.textAlign='center';
  const interval=live?(w>540?5:10):Math.max(1,Math.ceil(end/(w>670?10:5)));
  for(let t=Math.ceil(start/interval)*interval;t<=end;t+=interval){
    ctx.fillText(clock(t),x(t),h-3);
  }
  ctx.fillStyle='#e8edf2';ctx.fillRect(41,h-34,w-59,10);
  if(!live){
    const shade=gestures[gesture].color;
    for(const [a,b] of currentReview().ranges){
      const width=Math.max(2,x(b/1000)-x(a/1000));
      ctx.fillStyle=shade+'24';ctx.fillRect(x(a/1000),6,width,h-47);
      ctx.fillStyle=shade;ctx.fillRect(x(a/1000),h-41,width,5);
    }
  }
  rows.forEach((r,i)=>{
    if(r[0]<start||r[4]==null||r[1]==null)return;
    ctx.fillStyle=colors[r[4]];
    ctx.fillRect(x(r[0]),h-34,Math.max(1,x(rows[i+1]?.[0]??(live?now:end))-x(r[0])+.4),10);
  });
  for(const [index,color] of [[12,'#527bea'],[11,'#009a84']]){
    ctx.lineWidth=1.5;ctx.strokeStyle=color;ctx.beginPath();
    let gap=true;
    for(const r of rows){
      if(r[0]<start||r[index]==null||r[1]==null){gap=true;continue}
      if(gap)ctx.moveTo(x(r[0]),y(r[index]));else ctx.lineTo(x(r[0]),y(r[index]));
      gap=false;
    }
    ctx.stroke();
  }
  if(!live&&clip.id){
    ctx.setLineDash([6,5]);ctx.strokeStyle='#de8a1f';ctx.beginPath();
    let gap=true;
    for(const r of rows){
      if(r[13]==null){gap=true;continue}
      if(gap)ctx.moveTo(x(r[0]),y(r[13]));else ctx.lineTo(x(r[0]),y(r[13]));
      gap=false;
    }
    ctx.stroke();ctx.setLineDash([]);
  }else if(threshold!=null){
    ctx.setLineDash([6,5]);ctx.strokeStyle='#de8a1f';ctx.beginPath();
    ctx.moveTo(41,y(threshold));ctx.lineTo(w-18,y(threshold));ctx.stroke();ctx.setLineDash([]);
  }
  ctx.fillStyle='#182e48';ctx.fillRect(x(now)-1,6,2,h-27);
  ctx.beginPath();ctx.arc(x(now),7,4,0,Math.PI*2);ctx.fill();
}
function position(e){return Math.min(1,Math.max(0,(e.offsetX-41)/(chart.clientWidth-59)))}
chart.onclick=e=>{if(view==='relecture')seek(position(e)*clip.seconds)};
chart.onkeydown=e=>{
  if(view==='relecture'&&['ArrowLeft','ArrowRight'].includes(e.key)){
    e.preventDefault();seek(video.currentTime+(e.key==='ArrowLeft'?-1:1));
  }
};
chart.onpointermove=e=>{
  if(view!=='relecture')return;
  const t=position(e)*clip.seconds, r=rowAt(clip.rows,t), tip=$('#tip');
  tip.hidden=false;
  tip.textContent=clock(t)+(r?' · G '+fmt(r[11],3)+' · D '+fmt(r[12],3)+(r[1]==null?' · Suivi perdu':r[4]==null?' · Calibration':' · N'+r[4]):' · Calibration');
  tip.style.left=Math.max(0,Math.min(e.offsetX+8,chart.clientWidth-tip.offsetWidth))+'px';
};
chart.onpointerleave=()=>$('#tip').hidden=true;
new ResizeObserver(()=>{if(clip||view==='direct')draw()}).observe(chart);

function drawEyes(box){
  const canvas=$('#eyes');
  $('#zoom').hidden=!box||video.seeking||video.readyState<2||$('#loupe').getAttribute('aria-pressed')!=='true';
  if($('#zoom').hidden)return;
  const [x,y,w,h]=box;
  canvas.getContext('2d').drawImage(video,x*video.videoWidth,y*video.videoHeight,
    w*video.videoWidth,h*video.videoHeight,0,0,canvas.width,canvas.height);
}
function showSession(){
  const custom=Boolean(clip.id);
  $('#session').hidden=$('#sessionReport').hidden=!custom;
  $('#loupe').hidden=false;
  $('#rf').hidden=custom;
  $('#zoom').hidden=true;
  $('#focus').hidden=custom||example<0;
  if(!custom){
    setMetrics([['eye','Yeux · EAR'],['mouth','Bouche · MAR'],['angle','Baisse de tête'],['history','Fermeture · 30 s']]);
    return;
  }
  setMetrics([['eye','Œil gauche'],['eye','Œil droit'],['mouth','Bouche · MAR'],['history','Fermeture']]);
  const s=clip.summary, times=s.seconds_by_level;
  $('#sessionTitle').textContent=clip.name;
  showSaveState();
  $('#summary').textContent=fmt(s.duration_s,1)+' s · '+fmt(s.frames,0)+' images · '+s.starts+
    (s.starts===1?' début d’alerte':' débuts d’alerte')+' · Suivi '+fmt(s.tracking_pct,1)+' %';
  $('#mp4').href=clip.src;
  $('#archive').href='/sessions/'+clip.id+'/bilan.zip';
  const stem='Fay9-'+clip.id.slice(0,8);
  $('#mp4').download=stem+'.mp4';
  $('#archive').download=stem+'.zip';
  $('#help').textContent='Cliquez sur une alerte pour figer le visage au déclenchement.';
  $('#sessionStats').innerHTML=card('Temps en alerte',fmt(times[1]+times[2]+times[3],1)+' s','Niveaux 1 à 3')+
    card('Danger · N3',fmt(times[3],1)+' s','Durée cumulée')+
    card('Fermetures ≥ 1 s',clip.events.filter(e=>e.type==='longue').length,'Détectées par les règles')+
    card('Images sans suivi',s.lost,'Sur '+s.frames+' images');
  $('#distribution').innerHTML=times.map((v,i)=>'<div><span>N'+i+' · '+statusName[i]+'</span><div><i style="width:'+
    100*v/s.duration_s+'%;background:'+colors[i]+'"></i></div><b>'+fmt(v,1)+' s</b></div>').join('');
  $('#quality').textContent=!s.calibrated?'Aucun instant exploitable après calibration. Filmez le visage de face pendant plus de trois secondes.':
    (s.fps<4?'Cadence faible. Les fermetures prolongées peuvent être manquées. ':'')+
    (s.fallback?'Le seuil de secours a été utilisé pendant cette séquence. ':'')+
    'Les durées par niveau excluent la calibration et les pertes de suivi.';
}
function openSession(index,editor=false){
  if(view!=='relecture'){
    history.pushState(null,'','#relecture');
    route();
  }
  choice.value=String(index);
  select(0,editor);
  window.scrollTo(0,0);
}
function addSession(data,name,recorded,restore=false){
  if(clips.some(item=>item.id===data.id))return;
  const index=clips.push({...data,name,recorded})-1;
  choice.add(new Option((data.revision?'✓ ':'')+name,index));
  if(recorded){
    lastRecording=index;
    $('#last').hidden=false;
  }
  if(!restore&&view==='evaluation'&&!$('#reviewPDF').hidden)reviewEvaluation();
  if(!restore){
    try{
      const saved=JSON.parse((sessionStorage.getItem('fay9') ?? sessionStorage.getItem('vigie'))||'[]');
      sessionStorage.setItem('fay9',JSON.stringify([...saved,{id:data.id,name,recorded}]));
    }catch{/* Le navigateur peut désactiver le stockage de session. */}
    if(view==='relecture'||(recorded&&view==='direct'))openSession(index);
  }
}
function libraryWarning(message){
  $('#libraryWarning').hidden=false;
  $('#libraryWarning').textContent=message;
}
function savedClips(){
  return clips.filter(d=>d.revision).sort((a,b)=>b.saved_at.localeCompare(a.saved_at));
}
function updateLibrary(){
  const saved=savedClips();
  $('#libraryCount').textContent=saved.length;
  const list=$('#libraryItems');
  list.replaceChildren();
  if(!saved.length)list.innerHTML='<p>Importez une vidéo ou arrêtez une capture, puis cliquez sur « Sauvegarder » au-dessus du lecteur.</p>';
  for(const item of saved){
    const button=reviewButton('',()=>{
      $('#libraryDialog').close();
      openSession(clips.indexOf(item));
    });
    const title=document.createElement('b'),info=document.createElement('small'),status=document.createElement('span');
    title.textContent=item.name;
    info.textContent=(item.recorded?'Webcam':'Import')+' · '+new Date(item.saved_at).toLocaleString('fr-FR')+' · '+fmt(item.seconds,1)+' s';
    const reviews=Object.values(item.reviews);
    status.textContent=reviews.reduce((n,r)=>n+r.ranges.length,0)+' annotations · '+
      reviews.filter(r=>r.done).length+'/3 catégories validées';
    button.append(title,info,status);
    button.insertAdjacentHTML('beforeend',icon('chev'));
    list.append(button);
  }
}
$('#library').hidden=!online;
$('#library').onclick=()=>{
  video.pause();
  updateLibrary();
  $('#libraryDialog').showModal();
};
$('#closeLibrary').onclick=()=>$('#libraryDialog').close();
function showSaveState(){
  const button=$('#saveSession');
  button.disabled=!!clip.saving;
  button.hidden=!!clip.revision&&!clip.saveError&&!clip.saving;
  button.lastChild.textContent=clip.saving?'Sauvegarde…':clip.saveError?'Réessayer':'Sauvegarder';
  const notice=clip.saving?'Écriture sur ce poste en cours…':clip.saveError||
    (clip.revision?'✓ Dans la bibliothèque · Modifications enregistrées automatiquement.':
    'Session temporaire. Sauvegardez la vidéo muette, les mesures et les annotations sur ce poste.');
  $('#saveState').classList.toggle('failed',!!clip.saveError);
  $('#saveState').textContent=$('#storageNotice').textContent=notice;
}
$('#saveSession').onclick=()=>{
  if(dirtyRange()){
    reviewMode(true);
    $('#reviewError').textContent='Ajoutez ou annulez l’intervalle avant de sauvegarder.';
    return;
  }
  persistSession(clip);
};
async function persistSession(item){
  // Une nouvelle modification pendant la copie du MP4 sera envoyée à la révision suivante.
  item.toSave=true;
  if(item.saving)return;
  item.saving=true;
  item.saveError='';
  if(clip===item)showSaveState();
  try{
    while(item.toSave){
      item.toSave=false;
      const {name,recorded,reviews,revision=0}=item;
      const response=await fetch('/library/'+item.id,{method:'PUT',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({name,recorded,reviews,revision})});
      if(!response.ok){
        const error=await response.json();
        throw Error(typeof error.detail==='string'?error.detail:'Sauvegarde refusée. Vérifiez les annotations.');
      }
      const saved=await response.json();
      item.revision=saved.revision;
      item.saved_at=saved.saved_at;
      choice.options[clips.indexOf(item)].textContent='✓ '+name;
      updateLibrary();
    }
    try{
      sessionStorage.removeItem(reviewKey(item));
      sessionStorage.removeItem(reviewKey(item).replace(/^fay9:/,'vigie:'));
      const temp=JSON.parse((sessionStorage.getItem('fay9') ?? sessionStorage.getItem('vigie'))||'[]');
      sessionStorage.setItem('fay9',JSON.stringify(temp.filter(d=>d.id!==item.id)));
    }catch{/* La bibliothèque sur disque fait autorité. */}
  }catch(err){
    item.saveError='Modifications non sauvegardées. '+(err.name==='TypeError'?'Vérifiez le serveur local.':err.message);
    if(clip!==item||view!=='relecture')libraryWarning(item.name+' · '+item.saveError);
  }finally{
    item.saving=false;
    if(clip===item)showSaveState();
  }
}
window.addEventListener('beforeunload',e=>{
  if(clips.some(item=>item.saving||item.saveError)){e.preventDefault();e.returnValue=true}
});
async function restoreSessions(){
  if(!online)return;
  try{
    const response=await fetch('/library');
    if(!response.ok)throw Error();
    const library=await response.json();
    for(const item of library.items){
      const {signals,...entry}=item;
      entry.reviews=readReviews(entry.reviews,entry.seconds);
      entry.startsByType=alertStarts(signals.map(([t,level,reason])=>[t,null,null,null,level,null,reason]));
      addSession(entry,entry.name,entry.recorded,true);
    }
    if(library.skipped)libraryWarning(library.skipped+' sauvegarde(s) incomplète(s) ou illisible(s).');
  }catch{libraryWarning('Bibliothèque indisponible. Vérifiez le serveur local puis actualisez la page.')}
  updateLibrary();
  let saved;
  try{saved=JSON.parse((sessionStorage.getItem('fay9') ?? sessionStorage.getItem('vigie'))||'[]')}catch{return}
  for(const entry of saved){
    if(!/^[a-f0-9]{32}$/.test(entry.id)||clips.some(d=>d.id===entry.id))continue;
    try{
      const response=await fetch('/sessions/'+entry.id+'/session.json');
      if(response.ok)addSession(await response.json(),entry.name,entry.recorded,true);
    }catch{/* Une session expirée ne doit pas empêcher la lecture des autres. */}
  }
}
async function importVideo(){
  const file=$('#file').files[0];
  $('#file').value='';
  if(!file||upload)return;
  video.pause();
  upload=new AbortController();
  $('#feedback').hidden=false;
  $('#cancel').textContent='Annuler';
  $('#import').disabled=true;
  $('#progress').hidden=$('#cancel').hidden=false;
  $('#progress').removeAttribute('value');
  $('#message').textContent='Import local de '+file.name+'…';
  try{
    const response=await fetch('/analyse',{method:'POST',body:file,signal:upload.signal});
    if(!response.ok)throw new Error('Le serveur local a refusé le fichier.');
    const reader=response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer='';
    while(true){
      const {value,done}=await reader.read();
      if(done)throw new Error('Analyse interrompue.');
      buffer+=value;
      const lines=buffer.split('\n');
      buffer=lines.pop();
      for(const line of lines){
        const update=JSON.parse(line);
        if(update.error)throw new Error(update.error);
        if(update.clip){
          $('#feedback').hidden=true;
          addSession(update.clip,file.name,false);
          return;
        }
        if(update.progress!=null)$('#progress').value=update.progress;
        $('#message').textContent='Analyse de '+file.name+' · '+update.frames+' images'+
          (update.progress==null?'':' · '+update.progress+' %');
      }
    }
  }catch(error){
    $('#progress').hidden=true;
    $('#cancel').textContent='Fermer';
    $('#feedback').hidden=error.name==='AbortError';
    $('#message').textContent=error.message;
  }finally{
    upload=null;
    $('#import').disabled=false;
  }
}
function placeholder(title,hint){
  $('#empty').hidden=false;
  $('#notice').textContent=title;
  $('#hint').textContent=hint;
}
function clearLive(){
  historyRows=[];liveEvents=[];previousLevel=null;liveTime=0;liveThreshold=null;lastTone=0;
  $('#fps').textContent='— FPS';
  status(null,'En attente');
  setValues(['—','—','—','—']);
  list();draw();
}
function stopCamera(message){
  const old=stream;
  stream=null;
  old?.close();
  resetCamera=false;
  finishing=false;
  $('#start').disabled=!online;
  $('#last').disabled=false;
  $('#recordingNote').textContent='Enregistrement local sans son. Cliquez sur Arrêter pour relire et télécharger la session.';
  $('#start').innerHTML=icon('camera')+'Démarrer';
  $('#start').classList.remove('stop');
  $('#reset').disabled=true;
  $('#webcam').removeAttribute('src');
  if(view!=='direct')return;
  setValues(['—','—','—','—']);
  $('#fps').textContent='— FPS';
  status(null,'Hors ligne');
  placeholder(message||'Webcam en veille',online?'Démarrez la caméra pour calibrer le suivi.':'Ouvrez lancer_dashboard.bat pour accéder au direct.');
}
function tone(level){
  if(!sound||!level||!audio)return;
  const osc=audio.createOscillator(), gain=audio.createGain();
  osc.frequency.value=[0,720,980,1250][level];
  osc.connect(gain);gain.connect(audio.destination);
  gain.gain.setValueAtTime(.09,audio.currentTime);
  gain.gain.exponentialRampToValueAtTime(.001,audio.currentTime+.19);
  osc.start();osc.stop(audio.currentTime+.20);
  lastTone=liveTime;
}
function liveFrame(frame){
  $('#empty').hidden=true;
  $('#webcam').src='data:image/jpeg;base64,'+frame.image;
  $('#fps').textContent=fmt(frame.fps,1)+' FPS';
  liveThreshold=frame.threshold;liveTime=frame.t;
  const level=frame.level;
  const description=!frame.face?'Suivi indisponible':level==null?'Calibration · Regardez droit devant vous':frame.reason;
  status(level,description);
  setValues([fmt(frame.left,3),fmt(frame.right,3),fmt(frame.mar),frame.closed==null?'—':fmt(frame.closed)+' s']);
  historyRows.push([liveTime,frame.left,null,null,level,null,null,null,null,null,null,frame.left,frame.right]);
  while(historyRows.length&&historyRows[0][0]<liveTime-30)historyRows.shift();
  if((level||0)>(Number(previousLevel)||0)||(!frame.face&&previousLevel!=='lost')){
    liveEvents.unshift({t:liveTime,level,title:level==null?'Visage perdu':kindName(frame.reason)});
    liveEvents.length=Math.min(100,liveEvents.length);
    list();
  }
  if(level>0&&(level!==previousLevel||liveTime-lastTone>=[0,8,2.6,.55][level]))tone(level);
  previousLevel=frame.face?level:'lost';
  $('#help').textContent=frame.fallback?'Seuil de secours · Recalibrez face à la caméra':'30 dernières secondes';
  draw();
}
function finishCamera(){
  finishing=true;
  $('#start').disabled=$('#reset').disabled=true;
  $('#start').textContent='Finalisation…';
  if(stream.readyState===WebSocket.OPEN)stream.send('stop');
}
$('#start').onclick=()=>{
  if(stream){finishCamera();return}
  clearLive();
  $('#last').disabled=true;
  $('#recordingNote').textContent='● Enregistrement en cours · Vidéo sans son · Cliquez sur Arrêter pour la conserver.';
  placeholder('Ouverture de la webcam…','Gardez les yeux ouverts et la tête droite pendant 3 secondes.');
  $('#start').innerHTML=icon('stop')+'Arrêter';
  $('#start').classList.add('stop');
  const ws=new WebSocket('ws://'+location.host+'/camera');
  stream=ws;
  ws.onopen=()=>{if(stream===ws){ws.send('frame');if(finishing)ws.send('stop')}};
  ws.onmessage=e=>{
    if(stream!==ws)return;
    const data=JSON.parse(e.data);
    if(data.error){stopCamera(data.error);return}
    if(data.clip){
      stopCamera();
      addSession(data.clip,'Webcam · '+new Date().toLocaleTimeString('fr-FR'),true);
      return;
    }
    if(finishing)return;
    if(!resetCamera)liveFrame(data);
    $('#reset').disabled=false;
    ws.send(resetCamera?'reset':'frame');
    resetCamera=false;
  };
  ws.onclose=()=>{if(stream===ws)stopCamera('Connexion interrompue. Vérifiez le serveur local.')};
};
$('#reset').onclick=()=>{resetCamera=true;previousLevel=null;$('#reset').disabled=true};
$('#sound').onclick=()=>{
  sound=!sound;
  if(sound){audio??=new AudioContext();audio.resume()}
  $('#sound').innerHTML=icon(sound?'sound':'mute')+(sound?'Son activé':'Son coupé');
  $('#sound').setAttribute('aria-pressed',sound);
};
window.addEventListener('pagehide',()=>{if(stream)stopCamera()});
function card(title,value,desc){
  return '<div class="stat"><span>'+title+'</span><b>'+value+'</b><small>'+desc+'</small></div>';
}
function bars(title,rows,labels,unit='',digits=0,cap=null){
  const max=cap||Math.max(1,...rows.flatMap(r=>r.slice(1)));
  const bar=v=>'<i style="width:'+100*v/max+'%"><b>'+fmt(v,digits)+unit+'</b></i>';
  return '<section><h2>'+title+'</h2><div class="legend"><span>'+labels[0]+'</span><span>'+labels[1]+'</span></div>'+
    rows.map(([name,a,b])=>'<div class="bar">'+name+'<div>'+bar(a)+bar(b)+'</div></div>').join('')+'</section>';
}
let byHour=true,reportVideos=[];
const recallText=s=>s.attendus?fmt(100*s.detectes/s.attendus,1)+' %':'N/A';
function reviewGraph(totals,recall){
  const value=s=>recall?(s.attendus?100*s.detectes/s.attendus:null):
    byHour?s.fausses_alertes*3600/s.seconds:s.fausses_alertes;
  const cap=recall?100:Math.max(1,...Object.values(totals).filter(s=>s.videos).map(value));
  const rows=gestureTypes.map(type=>{
    const s=totals[type],g=gestures[type],v=s.videos?value(s):null;
    const label=!s.videos?'À valider':recall?recallText(s):fmt(v,byHour?2:0);
    const detail=!s.videos?'Aucune vidéo validée':recall?s.detectes+' détectés sur '+s.attendus+' attendus':
      s.fausses_alertes+' sur '+fmt(s.seconds,1)+' s de vidéo';
    return '<div class="gestureBar"><div><b>'+g.label+'</b><small>'+detail+'</small></div>'+
      '<div class="track"><i style="width:'+100*(v??0)/cap+'%;background:'+g.color+'"></i></div>'+
      '<strong>'+label+'</strong></div>';
  }).join('');
  const title=recall?'Rappel par geste':'Fausses alertes';
  const control=recall?'<span>0 à 100 %</span>':'<div class="units"><button data-rate="total" aria-pressed="'+!byHour+'">Nombre</button>'+
    '<button data-rate="hour" aria-pressed="'+byHour+'">Par heure</button></div>';
  return '<section><div class="spread"><h2>'+title+'</h2>'+control+'</div>'+rows+'</section>';
}
function reviewEvaluation(){
  const report=$('#report'),button=$('#reviewPDF');
  button.disabled=true;
  if(restoring){report.textContent='Chargement des vidéos…';return}
  clips.forEach(ensureReview);
  const {videos,totals}=reviewedDataset(clips);
  reportVideos=videos;
  if(!videos.length){
    report.innerHTML='<section class="reviewEmpty">'+icon('chart')+'<h2>Aucune revue validée</h2>'+
      '<p>Dans Relecture, choisissez « Annoter » puis validez un geste après avoir vérifié toute la vidéo. Les graphiques et le PDF seront alors disponibles.</p>'+
      '<a class="btn primary" href="#relecture">Ouvrir la relecture</a></section>';
    return;
  }
  button.disabled=false;
  const coverage=gestureTypes.map(k=>card(gestures[k].label,totals[k].videos+' / '+videos.length,
    'Vidéos validées · '+fmt(totals[k].seconds,1)+' s')).join('');
  report.innerHTML='<div class="stats">'+card('Vidéos évaluées',videos.length,'Au moins un geste validé')+coverage+'</div>'+
    '<div class="grid reviewGraphs">'+reviewGraph(totals,true)+reviewGraph(totals,false)+'</div>'+
    '<section class="videoBreakdown"><h2>Résultats par vidéo</h2>'+
    '<p>Chaque case indique le rappel, puis les fausses alertes. Cliquez sur une vidéo pour la revoir.</p>'+
    '<div class="scrollTable"><table><thead><tr><th>Vidéo</th>'+gestureTypes.map(k=>'<th>'+gestures[k].label+'</th>').join('')+
    '</tr></thead><tbody></tbody></table></div></section>'+
    '<section class="method"><h2>Lecture des indicateurs</h2>'+
    '<p>Le rappel divise les gestes détectés par les gestes attendus sur les vidéos validées pour chaque catégorie. Les yeux comptent à partir de 1 s. N/A indique qu’aucun geste n’était attendu. Les catégories à valider sont exclues.</p>'+
    '<p>Une annotation explique au plus un début d’alerte du même type, même pour une fermeture brève. Le taux horaire utilise la durée totale validée pour ce geste. Sur une courte vidéo, ce taux peut varier fortement.</p>'+
    '<p>Les vidéos historiques utilisent les règles initiales. Les imports et captures utilisent le profil webcam. Les sessions temporaires restent disponibles dans cet onglet tant que le serveur est actif.</p></section>';
  const included=clips.filter(d=>gestureTypes.some(k=>d.reviews[k].done));
  const body=$('.videoBreakdown tbody');
  videos.forEach(({name,scores,seconds},i)=>{
    const row=body.insertRow(),cell=row.insertCell();
    const source=document.createElement('small');
    source.textContent=(included[i].id?'Profil webcam':'Profil initial')+' · '+fmt(seconds,1)+' s';
    cell.append(reviewButton(name,()=>openSession(clips.indexOf(included[i]),true)),source);
    for(const type of gestureTypes){
      const td=row.insertCell(),s=scores[type];
      if(!s){td.textContent='À valider';continue}
      const pct=s.attendus?100*s.detectes/s.attendus:0;
      td.innerHTML='<b>'+recallText(s)+'</b> · '+s.fausses_alertes+' FA'+
        '<div class="track"><i style="width:'+pct+'%;background:'+gestures[type].color+'"></i></div>'+
        '<small>'+s.detectes+' / '+s.attendus+' détectés · '+fmt(s.fausses_alertes*3600/seconds,2)+' FA/h</small>';
    }
  });
  $('.reviewGraphs').onclick=e=>{
    const rate=e.target.dataset.rate;
    if(!rate)return;
    byHour=rate==='hour';
    $('.reviewGraphs section:last-child').outerHTML=reviewGraph(totals,false);
  };
}
$('#reviewPDF').onclick=async()=>{
  if(!online){window.print();return}
  const button=$('#reviewPDF');
  button.disabled=true;
  $('#pdfError').hidden=true;
  try{
    const response=await fetch('/rapport/annotations.pdf',{method:'POST',
      headers:{'Content-Type':'application/json'},body:JSON.stringify(reportVideos)});
    if(!response.ok)throw Error();
    const link=document.createElement('a');
    link.href=URL.createObjectURL(await response.blob());
    link.download='Fay9-evaluation-annotations.pdf';
    link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),10000);
  }catch{
    $('#pdfError').textContent='Export indisponible. Vérifiez le serveur local ou utilisez Ctrl + P pour enregistrer en PDF.';
    $('#pdfError').hidden=false;
  }finally{button.disabled=!reportVideos.length}
};

function evaluation(mode='reviews'){
  document.querySelectorAll('#modes button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.view===mode));
  $('#pdfError').hidden=true;
  $('#reviewPDF').hidden=mode!=='reviews';
  $('#baselinePDF').hidden=mode==='reviews';
  if(mode==='reviews'){reviewEvaluation();return}
  const {clips,dmd,scores}=dashboard;
  const pair=(a,b)=>a+' → '+b;
  let cards='',graphs='',notes='';
  if(mode==='rules'){
    const labels=['Avant · 78 % de l’EAR','Après · 60 % de l’EAR'];
    const times=[0,1].map(i=>[0,1,2,3].map(n=>clips.reduce((s,c)=>s+c.profiles[i].frames[n]/c.fps,0)));
    const starts=[0,1].map(i=>clips.reduce((s,c)=>s+c.profiles[i].starts,0));
    const seconds=times.map(r=>r[1]+r[2]+r[3]);
    cards=card('Débuts d’alerte',pair(...starts),'Transitions depuis N0')+
      card('Temps en alerte',pair(...seconds.map(t=>fmt(t,1)))+' s','N1, N2 et N3 cumulés')+
      card('Temps en danger',pair(...times.map(r=>fmt(r[3],1)))+' s','Niveau N3')+
      card('Images sans suivi',fmt(clips.reduce((s,c)=>s+c.lost,0),0),'Sur '+fmt(clips.reduce((s,c)=>s+c.frames,0),0)+' images');
    graphs=bars('Durée par niveau',statusName.map((name,n)=>['N'+n+' · '+name,times[0][n],times[1][n]]),labels,' s',1)+
      bars('Débuts d’alerte par vidéo',clips.map(c=>[c.name,...c.profiles.map(p=>p.starts)]),labels);
    notes='<h2>Comment lire ces résultats</h2><p>Les deux profils rejouent les mesures archivées des quatre AVI. Le seuil de fermeture, le délai N1 et le maintien de l’alerte changent ensemble. La relecture montre les règles initiales. Le direct utilise le profil webcam ajusté.</p><p>Consultez « Vidéos annotées » pour le rappel et les fausses alertes des séquences validées en relecture.</p>';
  } else if(mode==='dmd'){
    if(!dmd.length){$('#report').textContent='Rapport DMD indisponible.';return}
    const total=k=>dmd.reduce((s,r)=>s+r[k],0);
    const recall=i=>[0,1].map(j=>dmd.reduce((s,r)=>s+Number(r.recall.split('→')[i].split('/')[j]),0)).join('/');
    const labels=['Seuil 0,50','Seuil 0,70'];
    cards=card('Fausses alertes',pair(total('before'),total('after')),'Ensemble des plis')+
      card('Fermetures ≥ 1 s',pair(recall(0),recall(1)),'Détectées / annotées')+
      card('Conducteurs',dmd.length,'Un conducteur exclu par pli')+card('Cadence','3 FPS','Temporisation de 0,60 s');
    graphs=bars('Fausses alertes par conducteur',dmd.map(r=>['Sujet '+r.subject,r.before,r.after]),labels)+
      bars('Fermetures ≥ 1 s détectées',dmd.map(r=>['Sujet '+r.subject,...r.recall.split('→').map(v=>Number(v.split('/')[0]))]),labels);
    notes='<h2>Comparaison exploratoire des seuils</h2><p>Prédictions DMD archivées sur sept plis. Le seuil 0,70 a été choisi après examen du sujet 1, seul porteur de lunettes. Ce gain reste à confirmer sur de nouveaux conducteurs. L’API utilise 0,50 par défaut.</p>';
  } else {
    const a=scores.memoire,b=scores.apres;
    const labels=['Avant · 27 variables','Après · 4 variables'];
    cards=card('Accord avec les règles',pair(fmt(a.accord*100,1),fmt(b.accord*100,1))+' %','Sortie brute')+
      card('F1 macro',pair(fmt(a.f1_macro,3),fmt(b.f1_macro,3)),'Quatre niveaux')+
      card('N2 retrouvés',pair(a.vrais_n2,b.vrais_n2),'Sur '+b.n2+' fenêtres N2')+card('Fenêtres de test',fmt(b.n,0),'Validation hors sujet');
    graphs=bars('Scores globaux',[['Accord','accord'],['Précision','precision_macro'],['Rappel','rappel_macro'],['F1 macro','f1_macro']].map(([l,k])=>[l,100*a[k],100*b[k]]),labels,' %',1,100)+
      bars('Détection du niveau 2',[['Retrouvés','vrais_n2'],['Manqués','manques_n2'],['Faux positifs','faux_n2']].map(([l,k])=>[l,a[k],b[k]]),labels);
    notes='<h2>Référence de comparaison</h2><p>Le Random Forest est évalué sur les fenêtres des conducteurs exclus de l’entraînement. Les étiquettes proviennent des règles du prototype. Plusieurs fenêtres peuvent décrire un seul épisode.</p><p><a href="07_matrices_n2.png" target="_blank">Matrices de confusion</a> &nbsp; · &nbsp; <a href="comparaison_n2/avant_apres.csv" download>Métriques CSV</a></p>';
  }
  $('#report').innerHTML='<div class="stats">'+cards+'</div><div class="grid">'+graphs+'</div><section>'+notes+'</section>';
}
$('#modes').onclick=e=>{if(e.target.dataset.view)evaluation(e.target.dataset.view)};
// La revue humaine reste distincte des détections et des données de référence.
const fromTime=$('#fromTime'),toTime=$('#toTime');
const gestures={
  closed:{title:'Fermetures des yeux',label:'Yeux ≥ 1 s',name:'la fermeture',empty:'aucune fermeture',
    color:'#7950b8',help:'Marquez chaque fermeture, même brève, jusqu’à la réouverture des yeux.'},
  yawn:{title:'Bâillements',label:'Bâillements',name:'le bâillement',empty:'aucun bâillement',
    color:'#aa520d',help:'Marquez l’ouverture de la bouche jusqu’à sa fermeture. Excluez la parole.'},
  nod:{title:'Hochements de tête',label:'Hochements',name:'le hochement',empty:'aucun hochement',
    color:'#2366ac',help:'Marquez la descente de la tête jusqu’au retour à la position initiale.'}
};
let gesture='closed';
const currentReview=()=>clip.reviews[gesture];
let editIndex=-1;
const reviewKey=(d=clip)=> 'fay9:review:'+(d.id||d.filename+':'+d.seconds);
const reviewStorage=(d=clip)=>d.id?sessionStorage:localStorage;
function reviewMode(open){
  $('#editor').hidden=$('#reviewReport').hidden=!open;
  $('#events').hidden=open;
  $('#filters').hidden=open||view!=='relecture';
  $('#journalTab').setAttribute('aria-pressed',!open);
  $('#annotate').setAttribute('aria-pressed',open);
  $('.manual').hidden=view!=='relecture'||!clip?.reviews?.[gesture].ranges.length;
  if(open)video.pause();
}
$('#annotate').onclick=()=>reviewMode(true);
$('#journalTab').onclick=()=>reviewMode(false);
function ensureReview(d){
  if(!d.reviews){
    d.startsByType=alertStarts(d.rows);
    try{
      const saved=JSON.parse((reviewStorage(d).getItem(reviewKey(d)) ?? reviewStorage(d).getItem(reviewKey(d).replace(/^fay9:/,'vigie:'))));
      d.reviews=readReviews(saved,d.seconds);
    }catch{d.storageError=true;d.reviews=readReviews(null,d.seconds)}
  }
}
function loadReview(){
  ensureReview(clip);
  resetRange();
  renderReview();
}
function selectGesture(type){
  if(type===gesture)return;
  if(dirtyRange()){
    $('#reviewError').textContent='Terminez ou annulez la saisie avant de changer de geste.';
    return;
  }
  gesture=type;
  resetRange();
  renderReview();
  draw();
}
for(const button of document.querySelectorAll('#gestureTypes button')){
  button.onclick=()=>selectGesture(button.dataset.type);
}
function saveReview(ranges,done=false){
  clip.reviews[gesture]={ranges,done};
  try{
    reviewStorage().setItem(reviewKey(),JSON.stringify(clip.reviews));
    clip.storageError=false;
  }catch{clip.storageError=true}
  if(clip.revision||clip.saving)persistSession(clip);
  resetRange();
  renderReview();
  draw();
}
function dirtyRange(){
  const pending=editIndex>=0||!!fromTime.value||!!toTime.value||fromTime.validity.badInput||toTime.validity.badInput;
  $('#reviewError').textContent='';
  $('#discardRange').hidden=!pending;
  $('#reviewed').disabled=$('#csvReview').disabled=pending;
  $('#jsonReview').disabled=pending||!gestureTypes.some(type=>clip.reviews[type].done);
  $('#reviewStatus').textContent=pending?'Saisie en cours':currentReview().done?'Validée':'À valider';
  $('#reviewScores').hidden=$('#falseTimes').hidden=pending;
  return pending;
}
function resetRange(){
  editIndex=-1;
  $('#interval').reset();
  $('#saveRange').textContent='Ajouter '+gestures[gesture].name;
  dirtyRange();
}
function freezeAt(t){
  video.pause();
  seek(t);
}
function frameStep(delta){
  const t=video.currentTime;
  if(clip.id){
    const r=delta>0?clip.rows.find(row=>row[0]>t+.0006):clip.rows.findLast(row=>row[0]<t-.0006);
    freezeAt(r?r[0]:delta>0?clip.seconds:0);
  }else freezeAt((Math.floor(t*clip.fps+.0001)+delta)/clip.fps);
}
$('#prevFrame').onclick=()=>frameStep(-1);
$('#nextFrame').onclick=()=>frameStep(1);
function mark(field){
  video.pause();
  field.value=(Math.min(Math.round(video.currentTime*1000),Math.floor(clip.seconds*1000+1e-6))/1000).toFixed(3);
  dirtyRange();
}
$('#markStart').onclick=()=>mark(fromTime);
$('#markEnd').onclick=()=>mark(toTime);
$('#discardRange').onclick=resetRange;
$('#interval').oninput=dirtyRange;
$('#interval').onsubmit=e=>{
  e.preventDefault();
  const pair=[fromTime,toTime].map(field=>field.validity.stepMismatch?NaN:Math.round(field.valueAsNumber*1000));
  const ranges=currentReview().ranges.filter((_,i)=>i!==editIndex);
  ranges.push(pair);
  ranges.sort((a,b)=>a[0]-b[0]);
  try{checkRanges(ranges,clip.seconds)}
  catch(err){$('#reviewError').textContent=err.message;return}
  saveReview(ranges);
  $('#reviewDone').scrollIntoView({block:'nearest'});
};
$('#reviewed').onchange=e=>saveReview(currentReview().ranges,e.target.checked);
function reviewButton(label,action,symbol){
  const el=document.createElement('button');
  if(symbol){
    el.innerHTML=icon(symbol);
    el.setAttribute('aria-label',label);
    el.title=label;
  }else el.textContent=label;
  el.onclick=action;
  return el;
}
function renderReview(){
  const {ranges,done}=currentReview(),info=gestures[gesture];
  for(const button of document.querySelectorAll('#gestureTypes button')){
    button.setAttribute('aria-pressed',button.dataset.type===gesture);
    button.classList.toggle('validated',clip.reviews[button.dataset.type].done);
  }
  $('#gestureTitle').textContent=info.title;
  $('#gestureHelp').textContent=info.help;
  $('#csvReview').lastChild.textContent='CSV · '+(gesture==='closed'?'Yeux':info.label);
  $('.manual').textContent=info.title+' · manuel';
  $('.manual').style.setProperty('--shade',info.color);
  $('.manual').hidden=!ranges.length;
  $('#reviewed').checked=done;
  $('#reviewLabel').textContent=ranges.length?'Revue complète · '+info.title+' ('+ranges.length+')':'J’ai tout vérifié, '+info.empty+'.';
  if(clip.id)showSaveState();
  else $('#storageNotice').textContent=clip.storageError?'Stockage indisponible. Exportez avant de quitter.':'Sauvegarde locale dans ce navigateur, par vidéo.';
  $('#ranges').replaceChildren();
  ranges.forEach(([a,b],i)=>{
    const row=document.createElement('div');
    row.append(reviewButton(fmt(a/1000,3)+' → '+fmt(b/1000,3)+' s',()=>freezeAt(a/1000)),
      document.createTextNode(fmt((b-a)/1000,3)+' s'),
      reviewButton('Modifier '+info.name+' '+(i+1),()=>{
        if(dirtyRange())return $('#reviewError').textContent='Terminez ou annulez la saisie en cours.';
        editIndex=i;
        fromTime.value=a/1000;toTime.value=b/1000;
        $('#saveRange').textContent='Enregistrer';
        dirtyRange();
        freezeAt(a/1000);
        fromTime.focus();
      },'edit'),
      reviewButton('Supprimer '+info.name+' '+(i+1),()=>{
        if(dirtyRange())return $('#reviewError').textContent='Terminez ou annulez la saisie en cours.';
        if(confirm('Supprimer '+info.name+' de '+fmt((b-a)/1000,3)+' s ?'))
          saveReview(ranges.filter((_,j)=>j!==i));
      },'trash'));
    $('#ranges').append(row);
  });
  const target=$('#reviewScores tbody'),times=$('#falseTimes');
  target.replaceChildren();
  times.replaceChildren();
  for(const type of gestureTypes){
    const score=reviewScores(clip.startsByType,clip.seconds,clip.reviews[type],type);
    const row=target.insertRow();
    row.classList.toggle('selected',type===gesture);
    const button=reviewButton(gestures[type].label,()=>selectGesture(type));
    button.style.setProperty('--shade',gestures[type].color);
    row.insertCell().append(button);
    if(!score){
      const empty=row.insertCell();
      empty.colSpan=5;
      empty.textContent='Indéterminé · revue à valider';
      continue;
    }
    const values=[score.detectes+' / '+score.attendus,score.manques,
      score.rappel==null?'N/A':fmt(score.rappel*100,1)+' %',score.fausses_alertes,fmt(score.fausses_alertes_par_heure)];
    values.forEach((value,i)=>{
      const cell=row.insertCell();
      cell.dataset.label=$('#reviewScores thead tr').cells[i+1].textContent;
      cell.textContent=value;
    });
    if(type===gesture&&score.fausses_alertes){
      times.append('Revoir les fausses alertes · '+info.title);
      for(const t of score.fausses_alertes_s)times.append(reviewButton(fmt(t,3)+' s',()=>freezeAt(t)));
    }
  }
}
function exportReview(csv){
  const name=clip.filename||clip.name;
  const result=csv?reviewCSV(name,currentReview(),gesture):JSON.stringify({
    video:name,session:clip.id,duree_s:clip.seconds,
    gestes:Object.fromEntries(gestureTypes.map(type=>{
      const review=clip.reviews[type];
      return [type,{cible:gestures[type].title,annotator_status:review.done?'done':'todo',
        duree_min_rappel_s:type==='closed'?1:0,intervalles_ms:review.ranges,
        mesures:reviewScores(clip.startsByType,clip.seconds,review,type)}];
    }))
  },null,2);
  const link=document.createElement('a');
  link.href=URL.createObjectURL(new Blob([csv?'\ufeff':'',result],{type:csv?'text/csv;charset=utf-8':'application/json'}));
  link.download=name.replace(/[\\/:*?"<>|]/g,'_')+(csv?'-annotations-'+gesture+'.csv':'-evaluation.json');
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),10000);
}
$('#csvReview').onclick=()=>exportReview(true);
$('#jsonReview').onclick=()=>exportReview(false);

function route(){
  ++selection;
  $('#monitor').inert=false;
  $('#sessionLoading').hidden=true;
  if(stream&&!finishing)finishCamera();
  video.pause();
  const hash=location.hash.slice(1);
  view=Object.hasOwn(titles,hash)?hash:'relecture';
  const live=view==='direct', replay=view==='relecture';
  document.querySelectorAll('nav a').forEach(a=>a.toggleAttribute('aria-current',a.hash==='#'+view));
  $('#title').textContent=titles[view];
  $('#replayActions').hidden=!replay;
  $('#liveActions').hidden=!live;
  $('#evalActions').hidden=live||replay;
  $('#recordingNote').hidden=!live;
  $('#zoom').hidden=$('#session').hidden=$('#sessionReport').hidden=true;
  $('#monitor').hidden=!live&&!replay;
  $('#evaluation').hidden=live||replay;
  $('#annotate').hidden=!replay;
  $('#journalTab').disabled=live;
  reviewMode(false);
  if(view==='evaluation'){evaluation();return}
  video.hidden=$('#controls').hidden=$('#rf').hidden=$('#filters').hidden=!replay;
  $('#webcam').hidden=!live;
  $('#tip').hidden=true;
  if(live){
    $('#stage').classList.remove('marked');
    setMetrics([['eye','Œil gauche'],['eye','Œil droit'],['mouth','Bouche · MAR'],['history','Fermeture']]);
    $('#start').disabled=!online;
    $('#help').textContent='30 dernières secondes';
    if(!finishing){stopCamera();clearLive()}
  }else{
    $('#help').innerHTML=icon('pointer')+'Cliquez sur la frise pour naviguer';
    if(!clip){
      choice.value=String(Math.max(0,example));
      select(5);
    }else{
      showSession();
      $('#fps').textContent=fmt(clip.fps,0)+' FPS';
      $('#stage').classList.toggle('marked',annotated||!clip.clean);
      $('#empty').hidden=!video.error;
      list();update();
    }
  }
}
let restoring=true;
window.onhashchange=route;
route();
restoreSessions().finally(()=>{
  restoring=false;
  if(view==='evaluation'&&!$('#reviewPDF').hidden)reviewEvaluation();
});

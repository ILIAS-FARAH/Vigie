// Intervalles en millisecondes entières, comme les horodatages du moteur.
function checkRanges(ranges, seconds){
  if(!Array.isArray(ranges))throw Error('Liste d’intervalles invalide.');
  let previous=0;
  for(const pair of ranges){
    if(!Array.isArray(pair)||pair.length!==2||!pair.every(Number.isSafeInteger))
      throw Error('Indiquez le début et la fin à la milliseconde près.');
    const [a,b]=pair;
    if(a<0||b<=a||b>Math.floor(seconds*1000+1e-6))
      throw Error('Respectez 0 ≤ début < fin ≤ '+(Math.floor(seconds*1000+1e-6)/1000)+' s.');
    if(a<previous)throw Error('Deux intervalles du même type ne peuvent pas se chevaucher.');
    previous=b;
  }
}

const gestureTypes=['closed','yawn','nod'];
function readReviews(saved,seconds){
  // Ancien format de Vigie, limité aux yeux.
  const source=saved?.ranges?{closed:saved}:saved;
  const result={};
  for(const type of gestureTypes){
    const review=source?.[type]??{ranges:[],done:false};
    checkRanges(review.ranges,seconds);
    if(typeof review.done!=='boolean')throw Error('Statut de revue invalide.');
    result[type]=review;
  }
  return result;
}

// Chaque apparition d'un motif compte, même à niveau inchangé ou en cumul.
function alertStarts(rows){
  const starts={closed:[],yawn:[],nod:[]};
  const motifs={closed:/fermeture des yeux|clignement|oculaire/i,yawn:/b[aâ]illement/i,nod:/hochement/i};
  const active=new Set();
  for(const row of rows){
    if(!(row[4]>0)){active.clear();continue}
    const reason=row[6]||'';
    if(/indisponible/i.test(reason))continue; // Une ancienne trace peut conserver le niveau.
    for(const type of gestureTypes){
      if(!motifs[type].test(reason)){active.delete(type);continue}
      if(!active.has(type))starts[type].push(Math.round(row[0]*1000));
      active.add(type);
    }
  }
  return starts;
}

function reviewScores(starts,seconds,{ranges,done},type){
  checkRanges(ranges,seconds);
  if(!done)return null;
  const hits=[],falseStarts=[];
  let i=0;
  for(const t of starts[type]){
    while(i<ranges.length&&ranges[i][1]<=t)i++;
    if(i<ranges.length&&ranges[i][0]<=t)hits.push(i++);
    else falseStarts.push(t/1000);
  }
  const eligible=([a,b])=>type!=='closed'||b-a>=1000;
  const expected=ranges.filter(eligible).length;
  const detected=hits.filter(index=>eligible(ranges[index])).length;
  return {attendus:expected,detectes:detected,manques:expected-detected,
    rappel:expected?detected/expected:null,fausses_alertes:falseStarts.length,
    fausses_alertes_par_heure:falseStarts.length*3600/seconds,fausses_alertes_s:falseStarts};
}

function reviewCSV(name,{ranges,done},type='closed'){
  const header='video,start_s,end_s,label,duration_s,ge_1s,annotator_status,notes';
  const file='"'+name.replace(/^[\s=+@-]/,"'$&").replaceAll('"','""')+'"';
  const status=done?'done':'todo',sec=ms=>(ms/1000).toFixed(3);
  const rows=ranges.map(([a,b])=>[file,sec(a),sec(b),type,sec(b-a),Number(b-a>=1000),status,''].join(','));
  if(!rows.length)rows.push([file,'','',done?'none':'','','',status,''].join(','));
  return [header,...rows,''].join('\r\n');
}

// Chaque geste a sa propre durée validée. Ne pas moyenner les taux par vidéo.
function reviewedDataset(clips){
  const videos=[];
  const totals=Object.fromEntries(gestureTypes.map(type=>[type,
    {videos:0,seconds:0,detectes:0,attendus:0,fausses_alertes:0}]));
  for(const clip of clips){
    if(!gestureTypes.some(type=>clip.reviews[type].done))continue;
    const scores={};
    for(const type of gestureTypes){
      const score=reviewScores(clip.startsByType,clip.seconds,clip.reviews[type],type);
      if(!score)continue;
      const total=totals[type];
      total.videos++;
      total.seconds+=clip.seconds;
      scores[type]={};
      for(const key of ['detectes','attendus','fausses_alertes']){
        scores[type][key]=score[key];
        total[key]+=score[key];
      }
    }
    videos.push({name:clip.filename||clip.name,seconds:clip.seconds,profile:clip.id?'webcam':'initial',scores});
  }
  return {videos,totals};
}
if(typeof module!=='undefined')module.exports={checkRanges,readReviews,alertStarts,reviewScores,reviewCSV,reviewedDataset};

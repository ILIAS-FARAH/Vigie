const {test}=require('node:test');
const assert=require('node:assert/strict');
const {reviewScores,checkRanges,reviewCSV,alertStarts,readReviews,reviewedDataset}=require('../src/review.js');
const row=(seconds,level,reason='Fermeture des yeux')=>[seconds,null,null,null,level,null,reason];

test('aucun score sur une revue incomplète, rappel non défini sans fermeture longue',()=>{
  const rows=[row(0,null),row(1,1)];
  assert.equal(reviewScores(alertStarts(rows),5,{ranges:[],done:false},'closed'),null);
  const score=reviewScores(alertStarts(rows),5,{ranges:[],done:true},'closed');
  assert.equal(score.rappel,null);
  assert.equal(score.fausses_alertes,1);
  assert.equal(score.fausses_alertes_par_heure,720);
});

test('une alerte par intervalle, escalades ignorées, perte de suivi et fin exclue',()=>{
  const rows=[row(0,0),row(1,1),row(1.2,2),row(1.3,3),row(1.4,null),row(1.6,1),
    row(2,0),row(2.5,1),row(3,0),row(5,3)];
  const review={done:true,ranges:[[1000,2000],[2400,2600],[4000,5000]]};
  assert.deepEqual(reviewScores(alertStarts(rows),10,review,'closed'),{attendus:2,detectes:1,
    manques:1,rappel:.5,fausses_alertes:2,fausses_alertes_par_heure:720,
    fausses_alertes_s:[1.6,5]});
});

test('motifs combinés, maintien, changement de geste et reprise de suivi',()=>{
  const starts=alertStarts([row(1,1,'Baillement prolonge'),
    row(1.5,3,'Cumul de signes : baillement + fermeture des yeux'),
    row(2,3,'Cumul de signes : fermeture des yeux + bâillement'),
    row(3,1,'Clignement lent / fatigue oculaire'),row(4,1,'Hochement de tete modere'),
    row(5,2,'Hochement de tête prononcé'),row(5.2,2,'Signal indisponible'),
    row(5.3,2,'Hochement de tete prononce'),row(6,null),row(7,2,'Hochement de tête')]);
  assert.deepEqual(starts,{closed:[1500],yawn:[1000],nod:[4000,7000]});
  const review={done:true,ranges:[[1000,2000],[3900,4100]]};
  assert.equal(reviewScores(starts,10,review,'closed').rappel,1);
  assert.equal(reviewScores(starts,10,review,'yawn').rappel,.5);
  const nod=reviewScores(starts,10,review,'nod');
  assert.equal(nod.rappel,.5);
  assert.deepEqual(nod.fausses_alertes_s,[7]);
});

test('ancienne revue préservée et chevauchement autorisé entre gestes distincts',()=>{
  const old={done:true,ranges:[[100,2000]]};
  const reviews=readReviews(old,3);
  assert.deepEqual(reviews.closed,old);
  assert.equal(reviews.yawn.done,false);
  reviews.yawn.ranges.push([500,1700]);
  assert.deepEqual(readReviews(reviews,3).nod,{done:false,ranges:[]});
  assert.match(reviewCSV('x',reviews.yawn,'yawn'),/,yawn,1.200,1,todo,/);
  assert.match(reviewCSV('x',old,'nod'),/,nod,1.900,1,done,/);
});

test('bornes entières, non superposées et dans la vidéo',()=>{
  for(const ranges of [[[NaN,20]],[[1,1]],[[-1,100]],[[0,2001]],[[1,3],[2,5]]])
    assert.throws(()=>checkRanges(ranges,2));
  checkRanges([[0,1000],[1000,2000]],2);
});

test('CSV jury, avec cas sans fermeture et brouillon',()=>{
  assert.match(reviewCSV('a,b.avi',{ranges:[[17,1017]],done:true}),/"a,b.avi",0.017,1.017,closed,1.000,1,done,/);
  assert.match(reviewCSV('x',{ranges:[],done:true}),/,,,none,,,done,/);
  assert.match(reviewCSV('x',{ranges:[],done:false}),/,todo,/);
});

test('synthèse par geste, pondération et exclusion des catégories en attente',()=>{
  const clips=[10,20,30].map(seconds=>({seconds,name:'x',reviews:readReviews(null,seconds),
    startsByType:{closed:[2000,8000],yawn:[7000],nod:[]}}));
  assert.equal(reviewedDataset(clips).videos.length,0);
  clips[0].reviews.closed={done:true,ranges:[[1000,3000]]};
  clips[1].reviews.closed={done:true,ranges:[[1000,3000],[4000,6000],[7000,9000]]};
  clips[1].reviews.yawn.done=true;
  clips[2].reviews.closed.ranges=[[1000,3000]];
  const {videos,totals}=reviewedDataset(clips);
  assert.equal(videos.length,2);
  assert.equal(videos[0].scores.yawn,undefined);
  assert.deepEqual(totals.closed,{videos:2,seconds:30,detectes:3,attendus:4,fausses_alertes:1});
  assert.deepEqual(totals.yawn,{videos:1,seconds:20,detectes:0,attendus:0,fausses_alertes:1});
  assert.equal(totals.nod.videos,0);
});

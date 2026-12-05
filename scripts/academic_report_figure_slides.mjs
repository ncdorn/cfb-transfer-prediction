// Native, editable academic figures for the existing two-slide presentation.
const C={ink:'#243746',gray:'#667581',rule:'#CCD6DE',blue:'#557C9A',
  pale:'#EBF2F8',teal:'#527F78',mint:'#EBF4F1',ochre:'#9A8053',
  sand:'#F7F2E9',white:'#FFFFFF'};

function drawing(slide) {
  for(const s of [...slide.shapes.items]) s.delete();
  slide.size={width:1280,height:760};slide.background.fill=C.white;
  function text(value,x,y,w,h=28,pt=14,bold=false,align='left',color=C.ink,name='Body') {
    const s=slide.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h},
      fill:'none',line:{fill:'none',width:0}});
    s.text=value;s.text.style={typeface:'Arial',fontSize:`${pt}pt`,bold,color,
      alignment:align,verticalAlignment:'middle',insets:{left:2,right:2,top:0,bottom:0},wrap:'none'};return s;
  }
  function rect(name,x,y,w,h,fill=C.white,edge=C.ink,dashed=false) {
    return slide.shapes.add({geometry:'roundRect',name,position:{left:x,top:y,width:w,height:h},
      fill,borderRadius:3,line:{fill:edge,width:edge==='none'?0:1.4,style:dashed?'dashed':'solid'}});
  }
  function line(x1,y1,x2,y2,color=C.ink,width=1.2,dashed=false,tip=false) {
    return slide.shapes.add({geometry:'connector',kind:'straight',position:{
      left:Math.min(x1,x2),top:Math.min(y1,y2),width:Math.abs(x2-x1),height:Math.abs(y2-y1),
      horizontalFlip:x2<x1,verticalFlip:y2<y1},line:{fill:color,width,style:dashed?'dashed':'solid'},
      ...(tip?{tail:{type:'triangle',width:'sm',length:'sm'}}:{})});
  }
  function connect(a,b,fromSide='right',toSide='left',dashed=false,color=C.ink) {
    return slide.shapes.connect(a,b,{kind:fromSide==='right'&&toSide==='left'?'straight':'elbow',
      fromSide,toSide,line:{fill:color,width:1.5,style:dashed?'dashed':'solid'},
      tail:{type:'triangle',width:'sm',length:'sm'}});
  }
  function calendar(x,y,label,w=80,h=84) {
    const s=rect('Season record',x,y,w,h,C.white,C.blue);
    rect('Calendar heading',x+1,y+1,w-2,18,C.pale,'none');
    line(x+1,y+20,x+w-1,y+20,C.blue,1);
    for(const dx of [17,w-17])line(x+dx,y-5,x+dx,y+7,C.blue,2);
    text(label,x,y+23,w,25,13,false,'center',C.ink);
    for(let row=0;row<2;row++)for(let col=0;col<4;col++)
      rect('Observation-mask schematic',x+14+col*14,y+h-23+row*10,8,5,
        (row+col)%4===0?C.rule:C.blue,'none');
    return s;
  }
  function jersey(x,y,w=66,h=74) {
    const pts=[[2,25],[28,3],[40,3],[54,17],[68,3],[80,3],[106,25],[93,48],
      [80,40],[80,116],[28,116],[28,40],[15,48]].map(([a,b])=>[a*w/108,b*h/120]);
    const s=slide.shapes.add({geometry:'custom',name:'Transfer player icon',
      position:{left:x,top:y,width:w,height:h},fill:C.pale,line:{fill:C.blue,width:1.6},
      customPaths:[{width:w,height:h,commands:[{moveTo:{x:pts[0][0],y:pts[0][1]}},
        ...pts.slice(1).map(([a,b])=>({lineTo:{x:a,y:b}})),{close:{}}]}]});
    line(x+24*w/108,y+11*h/120,x+35*w/108,y+28*h/120,C.blue,1);
    line(x+84*w/108,y+11*h/120,x+73*w/108,y+28*h/120,C.blue,1);
    line(x+30*w/108,y+105*h/120,x+78*w/108,y+105*h/120,C.blue,1);
    rect('Jersey chest mark',x+w*.405,y+h*.38,w*.19,h*.035,C.blue,'none');
    return s;
  }
  function field(x,y,w=80,h=44) {
    const s=rect('Destination field icon',x,y,w,h,C.sand,C.ochre);
    rect('Field boundary',x+5,y+5,w-10,h-10,C.white,C.ochre);
    for(const fraction of [.25,.5,.75])line(x+w*fraction,y+5,x+w*fraction,y+h-5,C.ochre,1);
    for(const fraction of [.375,.625])for(const edge of [10,h-12])
      line(x+w*fraction,y+edge,x+w*fraction,y+edge+2,C.ochre,1);
    return s;
  }
  function database(x,y) {
    const s=slide.shapes.add({geometry:'custom',name:'Training corpus',
      position:{left:x,top:y,width:48,height:60},fill:C.pale,line:{fill:C.blue,width:1.5},
      customPaths:[{width:48,height:60,commands:[{moveTo:{x:0,y:9}},
        {lineTo:{x:0,y:50}},{cubicBezTo:{x1:0,y1:63,x2:48,y2:63,x:48,y:50}},
        {lineTo:{x:48,y:9}},{close:{}}]}]});
    for(const dy of [24,42])slide.shapes.add({geometry:'custom',name:'Corpus layer',
      position:{left:x,top:y+dy,width:48,height:10},fill:'none',line:{fill:C.blue,width:1.1},
      customPaths:[{width:48,height:10,commands:[{moveTo:{x:0,y:0}},
        {cubicBezTo:{x1:0,y1:11,x2:48,y2:11,x:48,y:0}}]}]});
    slide.shapes.add({geometry:'ellipse',name:'Corpus top',position:{left:x,top:y,width:48,height:18},
      fill:C.white,line:{fill:C.blue,width:1.5}});
    return s;
  }
  function panel(letter,label,x,y,w=1100) {
    text(`(${letter})`,x,y,40,28,15,true,'left',C.blue);
    text(label,x+42,y,w-42,28,15,false,'left',C.ink,'Panel heading');
  }
  return {text,rect,line,connect,calendar,jersey,field,database,panel};
}

export async function figureOne({presentation}) {
  const slide=presentation.slides.getItem(0);
  const {text,rect,line,connect,calendar,jersey,panel}=drawing(slide);
  text('Figure 1. Prediction task and temporal evaluation',48,21,1184,37,20,true,'left',C.ink,'Title');
  panel('a','Preseason forecasting task',48,83);
  const records=['t − 3','t − 2','t − 1'].map((label,i)=>calendar(80+104*i,148,label));
  text('Player history',80,244,288,26,14,false,'center');
  text('Production, GP and observation masks',61,276,330,24,11,false,'center',C.gray);
  const player=jersey(440,152);
  connect(records[2],player);
  text('Transfer',403,244,140,26,14,false,'center');
  text('QB / RB / WR / TE',387,276,172,24,11,false,'center',C.gray);
  const model=rect('Forecast model',605,158,163,64,C.pale,C.blue);
  text('Model',605,176,163,27,15,false,'center');
  connect(player,model);
  const outcome=rect('Regular-season outcome rates',912,132,300,116,C.mint,C.teal);
  for(const x of [969,976,983])line(x,148,x,163,C.teal,1.5);
  line(966,160,986,151,C.teal,1.3);
  line(1120,153,1152,153,C.teal,1.5);
  for(const x of [1120,1128,1136,1144,1152])line(x,153,x,159,C.teal,1.2);
  text('Count/game',922,172,135,28,14,false,'center');
  text('Yards/game',1067,172,135,28,14,false,'center');
  line(1062,146,1062,200,C.rule,1);
  line(926,211,1198,211,C.rule,1);
  text('GP: auxiliary output',927,216,270,25,11,false,'center',C.gray);
  connect(model,outcome);
  line(841,126,841,283,C.gray,1,true);
  text('Aug 1 cutoff',779,99,124,25,11,false,'center',C.gray);
  text('00:00 UTC',779,292,124,22,10,false,'center',C.gray);
  text('Outcome season t',912,276,300,24,12,false,'center');

  panel('b','Chronological model selection and final test',48,364,750);
  const left=263,step=103,w=88;
  ['2021','2022','2023','2024','2025'].forEach((yr,i)=>text(yr,left+i*step,414,w,25,12,false,'center'));
  for(const [r,label,n] of [[0,'Development fold 1',2],[1,'Development fold 2',3],[2,'Final refit',4]]) {
    const y=458+58*r;text(label,50,y,203,31,12);
    for(let i=0;i<=n;i++) {
      const train=i<n,test=n===4&&!train;
      rect(`${label}: ${2021+i}`,left+i*step,y,w,30,train?C.pale:test?C.sand:C.mint,train?C.rule:test?C.ochre:C.teal);
      text(train?'Train':test?'Test':'Validate',left+i*step,y,w,30,10,false,'center');
    }
  }
  text('All fitted transforms and pretraining respect each training boundary.',50,638,740,25,11,false,'left',C.gray);

  panel('c','2025 scoring cohort',863,364,368);
  const all=rect('All candidates',891,427,304,47);
  text('592 candidates predicted',891,427,304,47,14,false,'center');
  const accepted=rect('Audited positive-GP cohort',891,527,304,47,C.mint,C.teal);
  text('432 scored  (73.0%)',891,527,304,47,14,true,'center',C.teal);
  connect(all,accepted,'bottom','top');
  text('Excluded from rate scoring',891,592,304,23,10,false,'center',C.gray);
  text('159 unknown GP',891,618,304,24,12,false,'center',C.gray);
  text('1 verified GP = 0',891,647,304,24,12,false,'center',C.gray);
  text('Rates require verified positive participation.',863,676,368,23,10,false,'center',C.gray);
  text('Data: CFBD production and audited official participation. Destination inputs, when used, describe season t − 1.',48,721,1184,22,10,false,'left',C.gray);
  slide.speakerNotes.text=slide.speakerNotes.text.split('\nGraphic details:')[0];
  await presentation.render({slide:0});
  return {slide:slide.toSnapshot().aid,shapes:slide.shapes.items.length};
}

export async function figureTwo({presentation}) {
  const slide=presentation.slides.getItem(1);
  const {text,rect,line,connect,calendar,field,database,panel}=drawing(slide);
  text('Figure 2. Pretraining and transfer model architecture',48,21,1184,37,20,true,'left',C.ink,'Title');
  panel('a','Same-school pretraining and transfer fine-tuning',48,83);
  database(86,151);
  text('Same-school transitions',155,137,330,30,14);
  text('2014–2024, n = 12,774 rate pairs',155,175,340,27,12,false,'left',C.gray);
  const learned=rect('Transferred player encoder',565,142,195,70,C.pale,C.blue);
  text('Player encoder',565,160,195,31,14,false,'center');
  line(489,178,565,178,C.ink,1.3,false,true);
  text('Retain player weights',538,227,250,24,11,false,'center',C.gray);
  const transfer=rect('Transfer fine-tuning corpus',877,128,335,98,C.mint,C.teal);
  text('Transfer fine-tuning',877,140,335,29,14,false,'center');
  text('2021–2024, n = 894 rate pairs',877,180,335,25,12,false,'center',C.gray);
  connect(learned,transfer);
  text('Fusion, output heads and the optional destination encoder initialize afresh.',48,282,1184,25,12,false,'left',C.gray);

  panel('b','Network used for transfer forecasting',48,343);
  // Explicit recurrent unrolling replaces the previous generic neural-network art.
  const xs=[102,263,424];
  const cells=[];
  for(const [i,x] of xs.entries()) {
    const record=calendar(x+3,402,['t − 3','t − 2','t − 1'][i],78,70);
    const cell=rect(`GRU at history slot ${i+1}`,x,507,84,51,C.pale,C.blue);
    text('GRU',x,507,84,51,13,false,'center');
    connect(record,cell,'bottom','top');cells.push(cell);
  }
  connect(cells[0],cells[1]);connect(cells[1],cells[2]);
  line(102,578,508,578,C.blue,1);
  line(102,570,102,578,C.blue,1);
  line(508,570,508,578,C.blue,1);
  text('Shared weights, 48 hidden units',88,589,437,26,11,false,'center',C.gray);
  const plus=slide.shapes.add({geometry:'ellipse',name:'Add position encoding',
    position:{left:583,top:516,width:32,height:32},fill:C.white,line:{fill:C.ink,width:1.2}});
  text('+',583,516,32,32,16,false,'center');
  connect(cells[2],plus);
  text('Position',549,455,100,24,11,false,'center',C.gray);
  line(599,483,599,516,C.ink,1.2,false,true);
  const fusion=rect('Fusion MLP',698,501,128,63,C.mint,C.teal);
  text('Fusion MLP',698,501,128,63,13,false,'center');
  connect(plus,fusion);
  const heads=rect('Position-specific output heads',905,458,88,151,C.white,C.teal);
  for(const [i,p] of ['QB','RB','WR','TE'].entries()) {
    if(i)line(905,458+38*i,993,458+38*i,C.rule,1);
    text(p,905,458+38*i,88,37,12,false,'center');
  }
  connect(fusion,heads);
  text('Position heads',865,408,168,26,12,false,'center');
  const output=rect('Selected position output',1070,487,146,94,C.mint,C.teal);
  text('Count/game',1070,495,146,25,12,false,'center');
  text('Yards/game',1070,522,146,25,12,false,'center');
  text('GP (aux.)',1070,549,146,25,11,false,'center',C.gray);
  connect(heads,output);

  const destination=field(102,657,72,39);
  text('Destination t − 1',191,630,219,26,12,false,'left',C.ochre);
  const context=rect('Optional destination MLP',424,645,161,57,C.sand,C.ochre,true);
  text('Destination MLP',424,645,161,57,12,false,'center');
  connect(destination,context,'right','left',true,C.ochre);
  connect(context,fusion,'right','bottom',true,C.ochre);
  text('Optional context, concatenated before fusion',631,664,585,26,11,false,'left',C.gray);
  text('Primary model is player-only. Dashed branch denotes the destination variant. Calendar glyphs are schematic.',48,721,1184,22,10,false,'left',C.gray);
  slide.speakerNotes.text=slide.speakerNotes.text.split('\nAdditional architecture detail:')[0];
  await presentation.render({slide:1});
  return {slide:slide.toSnapshot().aid,shapes:slide.shapes.items.length};
}

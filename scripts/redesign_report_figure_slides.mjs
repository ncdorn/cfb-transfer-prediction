// Graphic-first redesign, applied to the two existing Artifact Session slides.
// All illustration parts, labels and connections remain native editable shapes.
const P={bg:'#F7F8FC',ink:'#152D40',muted:'#647589',line:'#DDE4ED',
  blue:'#4566E8',bluePale:'#E9EEFF',teal:'#007F78',tealPale:'#DDF3ED',
  lime:'#C9F27B',amber:'#C56D29',amberPale:'#FFF0DD',white:'#FFFFFF',navy:'#123C3B'};

function tools(slide) {
  slide.size={width:1280,height:800};slide.background.fill=P.bg;
  function shape(name,x,y,w,h,fill=P.white,edge='none',radius=0) {
    return slide.shapes.add({geometry:radius?'roundRect':'rect',name,
      position:{left:x,top:y,width:w,height:h},fill,
      line:{fill:edge,width:edge==='none'?0:1.5},...(radius?{borderRadius:radius}:{})});
  }
  function text(value,x,y,w,h=30,pt=16,color=P.ink,bold=false,align='left',name='Body') {
    const s=slide.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h},
      fill:'none',line:{fill:'none',width:0}});
    s.text=value;s.text.style={typeface:'Arial',fontSize:`${pt}pt`,color,bold,
      alignment:align,verticalAlignment:'middle',insets:0,wrap:'none'};return s;
  }
  function line(x1,y1,x2,y2,color=P.line,width=2,dashed=false,arrow=false) {
    const x=Math.min(x1,x2),y=Math.min(y1,y2);
    const s=slide.shapes.add({geometry:'connector',kind:'straight',
      position:{left:x,top:y,width:Math.abs(x2-x1),height:Math.abs(y2-y1),
        horizontalFlip:x2<x1,verticalFlip:y2<y1},
      line:{fill:color,width,style:dashed?'dashed':'solid'},
      ...(arrow?{tail:{type:'triangle',width:'med',length:'med'}}:{})});return s;
  }
  function circle(x,y,d,fill,edge='none') {
    return slide.shapes.add({geometry:'ellipse',position:{left:x,top:y,width:d,height:d},
      fill,line:{fill:edge,width:edge==='none'?0:2}});
  }
  function path(name,x,y,w,h,points,fill,edge='none') {
    return slide.shapes.add({geometry:'custom',name,position:{left:x,top:y,width:w,height:h},fill,
      line:{fill:edge,width:2},customPaths:[{width:w,height:h,
        commands:[{moveTo:{x:points[0][0],y:points[0][1]}},
          ...points.slice(1).map(([px,py])=>({lineTo:{x:px,y:py}})),{close:{}}]}]});
  }
  function arrow(a,b,color=P.blue,fromSide='right',toSide='left',dashed=false) {
    return slide.shapes.connect(a,b,{kind:fromSide==='right'&&toSide==='left'?'straight':'elbow',
      fromSide,toSide,line:{fill:color,width:3,style:dashed?'dashed':'solid'},
      tail:{type:'triangle',width:'med',length:'med'}});
  }
  function calendar(x,y,label,color=P.blue,compact=false) {
    const w=compact?78:100,h=compact?82:125;
    const frame=shape('History calendar',x,y,w,h,P.white,P.line,10);
    shape('Calendar band',x,y,w,compact?22:32,color,'none',6);
    for(const dx of [20,w-20]) line(x+dx,y-5,x+dx,y+9,P.ink,3);
    text(label,x,y+(compact?28:43),w,28,compact?13:17,color,true,'center');
    if(!compact) for(let row=0;row<2;row++) for(let col=0;col<4;col++)
      shape('Observation mask schematic',x+15+col*18,y+82+row*16,10,7,
        (row+col)%4===0?P.line:P.bluePale,'none',2);
    return frame;
  }
  function jersey(x,y,w=108,h=120,color=P.blue) {
    const a=w/108,b=h/120;
    return path('Transfer jersey',x,y,w,h,[[0,25],[29,0],[41,10],[67,10],[79,0],[108,25],
      [91,51],[80,44],[80,120],[28,120],[28,44],[17,51]].map(([u,v])=>[u*a,v*b]),color);
  }
  function stadium(x,y,s=1,color=P.amber) {
    const frame=shape('Destination field icon',x,y,116*s,65*s,'none',color,9);
    shape('Field boundary',x+10*s,y+10*s,96*s,45*s,'none',color,3);
    line(x+58*s,y+10*s,x+58*s,y+55*s,color,1.5);
    for(const dx of [29,87]) line(x+dx*s,y+24*s,x+dx*s,y+41*s,color,1.5);
    return frame;
  }
  function database(x,y,color) {
    shape('Corpus stack',x,y+14,66,57,color);
    for(const dy of [0,24,48]) slide.shapes.add({geometry:'ellipse',name:'Corpus layer',
      position:{left:x,top:y+dy,width:66,height:28},fill:color,line:{fill:P.bg,width:2}});
  }
  return {shape,text,line,circle,path,arrow,calendar,jersey,stadium,database};
}

function clear(slide) {
  // Replace only the requested diagram objects, retaining slide IDs and notes.
  for(const shape of [...slide.shapes.items]) shape.delete();
}

export async function redesignOne({presentation}) {
  const slide=presentation.slides.getItem(0);clear(slide);
  const {shape,text,line,arrow,calendar,jersey}=tools(slide);
  text('FIGURE 1  /  PREDICTION TASK',56,27,950,25,11,P.blue,true);
  text('Forecasting a transfer’s first season',56,65,1168,56,30,P.ink,true,'left','Title');
  text('Up to three prior seasons inform a preseason forecast',58,123,1100,30,15,P.muted);

  text('PLAYER HISTORY',58,185,350,25,11,P.muted,true,'left','Panel heading');
  let last;
  for(const [i,label] of ['t − 3','t − 2','t − 1'].entries()) last=calendar(60+i*119,232,label);
  text('Production + participation + masks',60,377,385,25,12,P.muted);
  const player=jersey(528,229,116,129);
  text('Transfer',499,370,173,28,17,P.ink,true,'center');
  text('QB   RB   WR   TE',493,402,185,25,11,P.muted,false,'center');
  arrow(last,player);

  const field=shape('First-season production field',844,202,380,218,P.navy,'none',20);
  shape('Football field markings',863,221,342,180,'none','#31605C',8);
  for(const x of [920,977,1034,1091,1148]) line(x,223,x,398,'#31605C',1);
  text('SEASON t',874,224,315,25,11,P.lime,true);
  text('Count / game',874,269,315,42,25,P.white,true);
  text('Yards / game',874,316,315,42,25,P.white,true);
  text('Games played: auxiliary',874,373,315,25,12,'#B9D9D0');
  arrow(player,field,P.teal);
  line(765,197,765,424,P.amber,2,true);
  text('AUG 1',707,167,116,25,11,P.amber,true,'center');
  text('00:00 UTC',707,432,116,20,10,P.amber,false,'center');

  line(56,475,1224,475,P.line,1.5);
  text('Train on the past, test on an unseen year',56,496,790,30,18,P.ink,true,'left','Panel heading');
  const start=265,step=107,w=90;
  ['2021','2022','2023','2024','2025'].forEach((yr,i)=>text(yr,start+i*step,542,w,24,12,P.muted,false,'center'));
  for(const [r,label,n] of [[0,'Development 1',2],[1,'Development 2',3],[2,'Final refit',4]]) {
    const y=584+r*48;text(label,58,y,195,29,13,P.ink,r===2);
    for(let i=0;i<=n;i++) {
      const fill=i<n?P.bluePale:n===4?P.amber:P.teal;
      shape(`${label} ${2021+i}`,start+i*step,y,w,28,fill,'none',5);
      if(i===n) text(n===4?'TEST':'VALIDATE',start+i*step,y,w,28,9,P.white,true,'center');
    }
  }
  shape('Training key',58,740,15,10,P.bluePale);
  text('Train',81,731,80,25,10,P.muted);
  shape('Validation key',168,740,15,10,P.teal);
  text('Validate',191,731,100,25,10,P.muted);
  shape('Test key',300,740,15,10,P.amber);
  text('Test once',323,731,120,25,10,P.muted);

  line(854,510,854,745,P.line,1.5);
  text('2025 SCORING COVERAGE',902,501,322,25,11,P.muted,true);
  text('73.0%',899,533,325,86,53,P.teal,true);
  text('432 / 592 candidates',903,622,321,30,18,P.ink,true);
  shape('All forecast candidates',904,671,296,12,P.line,'none',5);
  shape('Audited positive-GP rate pairs',904,671,296*432/592,12,P.teal,'none',5);
  text('159 unknown GP + 1 zero GP',903,701,325,25,12,P.muted);
  text('Sources: CFBD + audited official participation. Rates require verified GP > 0.',56,774,1168,18,9,P.muted);
  slide.speakerNotes.text += '\nGraphic details: Calendar tiles show schematic observation masks, not measured player statistics. Blue denotes training/history, teal denotes rates/validation, amber denotes the test cutoff. The coverage bar uses the exact 432/592 proportion. All 592 candidates retain predictions. Each temporal fold fits preprocessing and pretraining only on permitted training years. Destination context uses t-1 team statistics.';
  await presentation.render({slide:0});return {slide:slide.toSnapshot().aid,shapes:slide.shapes.items.length};
}

export async function redesignTwo({presentation}) {
  const slide=presentation.slides.getItem(1);clear(slide);
  const {shape,text,line,circle,arrow,calendar,stadium,database}=tools(slide);
  text('FIGURE 2  /  MODEL DESIGN',56,27,1168,25,11,P.blue,true);
  text('Learn from stayers, adapt to transfers',56,65,1168,56,30,P.ink,true,'left','Title');
  text('Same-school pretraining initializes the player encoder',58,123,1168,30,15,P.muted);

  database(65,185,P.blue);
  text('12,774',154,174,250,55,32,P.blue,true);
  text('Same-school rate pairs',157,234,320,28,15,P.ink,true);
  text('2014–2024',157,266,250,25,12,P.muted);
  line(458,225,759,225,P.blue,3,false,true);
  text('PLAYER WEIGHTS',473,182,260,25,11,P.blue,true,'center');
  text('GRU + position + missing history',463,245,290,25,11,P.muted,false,'center');
  database(812,185,P.teal);
  text('894',900,174,250,55,32,P.teal,true);
  text('Transfer rate pairs',903,234,300,28,15,P.ink,true);
  text('2021–2024',903,266,250,25,12,P.muted);
  line(56,322,1224,322,P.line,1.5);

  // Three calendar slots feed a shared recurrent encoder, drawn as a neural graph.
  text('History',56,352,270,30,17,P.ink,true,'left','Panel heading');
  const calendars=[calendar(58,417,'t − 3',P.blue,true),calendar(145,417,'t − 2',P.blue,true),calendar(232,417,'t − 1',P.blue,true)];
  text('Values + masks',58,523,260,24,12,P.muted);
  const encoder=shape('Pretrained player encoder',381,397,212,165,P.ink,'none',16);
  text('GRU',404,409,166,36,23,P.white,true,'center');
  const nodes=[[423,475],[423,520],[483,455],[483,497],[483,539],[548,475],[548,520]];
  for(const a of nodes.slice(0,2)) for(const b of nodes.slice(2,5)) line(a[0],a[1],b[0],b[1],'#617B92',1.1);
  for(const a of nodes.slice(2,5)) for(const b of nodes.slice(5)) line(a[0],a[1],b[0],b[1],'#617B92',1.1);
  for(const [x,y] of nodes) circle(x-6,y-6,12,P.lime);
  text('48 hidden units',389,577,198,24,12,P.muted,false,'center');
  arrow(calendars[2],encoder);
  const fusion=shape('Fresh fusion MLP',698,421,133,120,P.tealPale,'none',14);
  text('Fusion',707,437,115,29,17,P.ink,true,'center');
  circle(746,484,14,P.teal);circle(770,484,14,P.teal);
  text('MLP',709,507,111,24,12,P.teal,false,'center');
  arrow(encoder,fusion,P.blue);
  text('+ position',599,397,95,20,9,P.muted,false,'center');
  const headFrames=[];
  for(const [i,p] of ['QB','RB','WR','TE'].entries()) {
    const h=shape(`${p} output head`,902,394+i*49,69,36,i===0?P.teal:P.white,i===0?P.teal:P.line,7);
    text(p,902,394+i*49,69,36,13,i===0?P.white:P.muted,true,'center');headFrames.push(h);
    arrow(fusion,h,P.teal);
  }
  text('Position heads',867,352,155,30,17,P.ink,true,'center','Panel heading');
  const targets=shape('Decoded model predictions',1044,405,180,173,P.navy,'none',14);
  text('Count / game',1060,425,148,34,16,P.white,true);
  text('Yards / game',1060,468,148,34,16,P.white,true);
  line(1060,514,1208,514,'#37605E',1);
  text('GP  auxiliary',1060,533,148,24,12,'#BCD9D1');
  arrow(headFrames[0],targets,P.teal);
  text('Predictions',1044,352,180,30,17,P.ink,true,'center','Panel heading');

  const field=stadium(73,655,.75);
  text('Destination',184,649,195,25,15,P.amber,true);
  text('Prior-season team stats',184,680,220,24,11,P.muted);
  const context=shape('Optional destination encoder',457,643,164,73,P.amberPale,P.amber,12);
  text('Context MLP',466,658,146,39,15,P.amber,true,'center');
  arrow(field,context,P.amber,'right','left',true);
  arrow(context,fusion,P.amber,'right','bottom',true);
  text('Optional branch',662,675,250,25,12,P.amber);
  text('Fresh fusion + heads',989,643,235,27,13,P.teal,true,'right');
  text('Fine-tune end to end',989,676,235,25,12,P.muted,false,'right');
  text('Primary: player-only GRU. Optional destination branch enters during transfer fine-tuning.',56,743,1168,25,12,P.muted);
  text('Source: frozen model contract. Final refit counts shown. Architectural icons are schematic.',56,774,1168,18,9,P.muted);
  slide.speakerNotes.text += '\nAdditional architecture detail: The last GRU state receives a learned position encoding. Missing complete history uses a learned replacement vector. The 48-unit fusion MLP and any destination encoder initialize afresh. The four heads are position-specific, with only the athlete\'s head selected. Neural graph and calendar artwork are schematic, not literal parameter counts or observed data. Fine-tuning uses 897 GP labels (894 complete rate pairs). Masked Huber loss on standardized count/game, yards/game and log(1+GP) has weights 0.5/0.5/0.1. Evaluation averages normalized rate MAE equally over targets and positions. Corpus counts refer to final refitting; earlier folds respect earlier boundaries.';
  await presentation.render({slide:1});return {slide:slide.toSnapshot().aid,shapes:slide.shapes.items.length};
}

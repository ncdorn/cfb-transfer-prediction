// Artifact Session callbacks for editable versions of report Figures 1 and 2.
// Run with the session's presentation, one callback per committed authoring call.
const C = {ink:'#182B40', muted:'#526477', blue:'#245DA8', teal:'#14786F',
  gold:'#966017', line:'#D7DFE7', paleBlue:'#EDF3FC', paleTeal:'#EAF5F2', paleGold:'#FCF4E6'};

function drawing(slide, height) {
  const scale = 1280 / 12;
  slide.size = {width:1280, height: Math.round(height * scale)};
  slide.background.fill = '#FFFFFF';
  function text(x,y,value,size=11,color=C.ink,bold=false,align='left',width=11.1,role='Body') {
    if (['Title','Panel heading'].includes(role) && value.endsWith('.')) {
      throw new Error('Heading has a trailing period');
    }
    const lines = value.split('\n').length;
    const fontPt = Math.round(size * 1.11 * 2) / 2;
    const h = lines * fontPt * 1.65;
    const shape = slide.shapes.add({geometry:'textbox', name:role,
      position:{left:(x-(align==='center'?width/2:0))*scale,
        top:(height-y)*scale-h/2,width:width*scale,height:h},
      fill:'none',line:{fill:'none',width:0}});
    shape.text = value;
    shape.text.style = {fontFamily:'Arial',typeface:'Arial',fontSize:`${fontPt}pt`,
      color,bold,alignment:align,verticalAlignment:'middle',insets:0,wrap:'none'};
    return shape;
  }
  function box(x,y,w,h,title,body='',fill=C.paleBlue,edge=C.line,dashed=false,ts=11,bs=10) {
    const shape = slide.shapes.add({geometry:'roundRect',name:title,
      position:{left:x*scale,top:(height-y-h)*scale,width:w*scale,height:h*scale},
      fill,line:{fill:edge,width:1.2,style:dashed?'dashed':'solid'},borderRadius:8});
    if(body) {
      text(x+w/2,y+h-.27,title,ts,C.ink,true,'center',w-.1,'Panel heading');
      text(x+w/2,y+(h-.4)/2,body,bs,C.ink,false,'center',w-.1);
    } else text(x+w/2,y+h/2,title,ts,C.ink,true,'center',w-.1);
    return shape;
  }
  function line(x1,y1,x2,y2,color=C.line,arrow=false,dashed=false) {
    if(x2<x1 || y2>y1) throw new Error('Use attached connectors for reverse lines');
    return slide.shapes.add({geometry:'connector',kind:'straight',
      position:{left:x1*scale,top:(height-y1)*scale,width:(x2-x1)*scale,height:(y1-y2)*scale},
      line:{fill:color,width:1.5,style:dashed?'dashed':'solid'},
      ...(arrow?{tail:{type:'triangle',width:'sm',length:'sm'}}:{})});
  }
  function connect(a,b,color=C.muted,fromSide='right',toSide='left',dashed=false) {
    return slide.shapes.connect(a,b,{kind:fromSide==='right'&&toSide==='left'?'straight':'elbow',
      fromSide,toSide,line:{fill:color,width:1.6,style:dashed?'dashed':'solid'},
      tail:{type:'triangle',width:'sm',length:'sm'}});
  }
  function panel(y,letter,title,isTitle=false) {
    text(.4,y,letter,12,C.blue,true,'left',.3);
    text(.73,y,title,13,C.ink,true,'left',10.8,isTitle?'Title':'Panel heading');
  }
  return {text,box,line,connect,panel};
}

export async function figureOne({presentation,input}) {
  const slide = presentation.slides.getItem(0);
  if(slide.shapes.items.length) throw new Error('Figure 1 must start from an empty slide');
  const {text,box,line,connect,panel} = drawing(slide,8.5);
  panel(7.83,'A','Forecast the first season after transfer',true);
  let last;
  for(const [x,label] of [[.45,'Season t - 3'],[1.9,'Season t - 2'],[3.35,'Season t - 1']]) {
    last=box(x,6.6,1.3,.8,label,'Player history',C.paleBlue,C.line,false,11,9);
  }
  text(2.55,6.27,'Count, yards, games played, per-game rates + observation masks',9,C.muted,false,'center',5.1);
  const forecast=box(5.55,6.6,1.65,.8,'Forecast','QB / RB / WR / TE');
  connect(last,forecast);
  const output=box(7.85,6.43,3.7,1.14,'First-season regular-season rates',
    'Count / game  +  yards / game\nGames played: auxiliary output',C.paleTeal);
  connect(forecast,output);
  text(.45,5.99,'Sources: CFBD player/team statistics + audited official participation',10,C.muted);
  text(.45,5.71,'Cutoff: August 1, 00:00 UTC of season t. Destination inputs use season t - 1.',10,C.muted);
  line(.45,5.46,11.55,5.46);
  panel(5.15,'B','Select chronologically and evaluate the frozen models once');
  const cols=[[3.25,'2021'],[4.95,'2022'],[6.65,'2023'],[8.35,'2024'],[10.05,'2025']];
  for(const [x,label] of cols) text(x+.75,4.8,label,11,C.ink,true,'center',1.5);
  for(const [y,label,n] of [[4.05,'Development fold 1',2],[3.25,'Development fold 2',3],[2.45,'Final refit + test',4]]) {
    text(.45,y+.26,label,10,C.ink,true,'left',2.7);
    cols.forEach(([x],i)=> {
      if(i<n) box(x,y,1.5,.52,'Train','',C.paleBlue,C.line,false,10);
      else if(i===n) box(x,y,1.5,.52,n===4?'Test':'Validate','',n===4?C.paleGold:C.paleTeal,n===4?C.gold:C.teal,false,10);
    });
  }
  text(.45,2.08,'Each fold fits preprocessing, pretraining and duration selection within its training boundary.',10,C.muted);
  line(.45,1.81,11.55,1.81);
  panel(1.48,'C','2025 predictions and audited scoring coverage');
  const cohort=box(.45,.38,2.35,.8,'592 candidates','All receive predictions',C.paleBlue,C.line,false,14);
  const scored=box(3.35,.38,2.8,.8,'432 scored (73.0%)','Complete rates, verified GP > 0',C.paleTeal,C.line,false,14);
  connect(cohort,scored);
  text(6.55,.94,'159 unknown GP  +  1 verified GP = 0',11,C.ink,true,'left',5);
  text(6.55,.57,'Undefined rates excluded. Unknown participation stays unknown.',9,C.muted,false,'left',5);
  slide.speakerNotes.text = input.notes;
  await presentation.render({slide:0});
  return {slide:slide.toSnapshot().aid,shapes:slide.shapes.items.length};
}

export async function figureTwo({presentation,input}) {
  if(presentation.slides.items.length!==1) throw new Error('Expected Figure 1 only');
  const slide=presentation.slides.add({width:1280,height:907});
  const {text,box,line,connect,panel}=drawing(slide,8.5);
  panel(8.12,'A','Learn player representations, then adapt to transfers',true);
  const pre=box(.45,6.45,3.15,1.2,'1  Same-school pretraining',
    '2014-2024 next-season outcomes\n12,774 complete rate pairs');
  const weights=box(4.25,6.45,3.3,1.2,'Transfer player weights only',
    'GRU + position encoding\n+ missing-history representation');
  const fine=box(8.2,6.45,3.35,1.2,'2  Transfer fine-tuning',
    '2021-2024 transfer outcomes\n894 rate pairs, 897 GP labels',C.paleTeal);
  connect(pre,weights,C.blue);connect(weights,fine,C.blue);
  text(.45,6.12,'Counts show the final refit corpus. Development folds use only their permitted earlier outcomes.',10,C.muted);
  text(.45,5.8,'Initialize fusion, output heads and any destination encoder afresh, then fine-tune the full network.',10,C.muted);
  line(.45,5.5,11.55,5.5);
  panel(5.15,'B','Transfer forecasting network');
  const history=box(.45,3.61,2.45,1.02,'Three calendar seasons',
    '5 values / season + masks\nRoster flags + season offset',C.paleBlue,C.line,false,11,9.5);
  const player=box(3.45,3.61,2.15,1.02,'Player representation',
    'GRU (48 hidden units)\n+ learned position encoding',C.paleBlue,C.line,false,11,9);
  text(3.45,3.27,'No observed history: learned vector',8.5,C.muted,false,'left',2.8);
  const fusion=box(6.25,3.61,1.85,1.02,'Fusion MLP','48 units + ReLU',C.paleTeal);
  const head=box(8.65,3.61,2.9,1.02,'Position-specific head','Select QB / RB / WR / TE',C.paleTeal);
  connect(history,player);connect(player,fusion);connect(fusion,head);
  const destination=box(.45,1.82,3.2,1.02,'Optional destination branch',
    'Prior-season team production\n6 values + observation masks',C.paleGold,C.gold,true);
  const context=box(4.15,1.82,1.8,1.02,'Destination MLP','48 units + ReLU',C.paleGold,C.gold,true,10,9);
  connect(destination,context,C.gold,'right','left',true);
  connect(context,fusion,C.gold,'right','bottom',true);
  text(6.25,2.01,'Concatenate when enabled',9,C.gold,false,'left',2.3);
  const predictions=box(8.65,1.82,2.9,1.12,'Three predictions',
    'Count / game     Yards / game\nGames played (auxiliary)',C.paleTeal,C.line,false,11,9.5);
  connect(head,predictions,C.teal,'bottom','top');
  text(.45,1.43,'Primary model: player-only. Destination comparison adds the dashed branch during transfer fine-tuning.',10,C.muted);
  line(.45,1.16,11.55,1.16);
  text(.45,.83,'Training',10,C.ink,true,'left',1);
  text(1.55,.83,'Masked Huber on standardized count/game, yards/game and log(1 + GP), weights 0.5 / 0.5 / 0.1',9.5,C.ink,false,'left',10);
  text(.45,.43,'Evaluation',10,C.ink,true,'left',1);
  text(1.55,.43,'Position- and target-balanced normalized rate MAE. GP is a secondary diagnostic.',10,C.ink,false,'left',10);
  slide.speakerNotes.text=input.notes;
  await presentation.render({slide:1});
  return {slide:slide.toSnapshot().aid,shapes:slide.shapes.items.length};
}

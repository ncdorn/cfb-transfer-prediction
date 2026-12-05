// Append Figures 5 and 6 using the saved one-time test report only.
// Input values are report summaries; no predictions or errors are recomputed.
const C={ink:'#243746',gray:'#667581',rule:'#CCD6DE',blue:'#557C9A',teal:'#527F78',baseline:'#9BA5AE',white:'#FFFFFF'};

function canvas(presentation,replaceIndex) {
  const slide=replaceIndex===undefined?presentation.slides.add({width:1280,height:760}):presentation.slides.getItem(replaceIndex);
  if(replaceIndex!==undefined) {
    for(const shape of [...slide.shapes.items])shape.delete();
    const charts=slide.charts.items.map(c=>c.toSnapshot().aid);
    if(charts.length)presentation.delete(charts);
  }
  slide.background.fill=C.white;
  function text(value,x,y,w,h=28,pt=13,bold=false,align='left',color=C.ink,name='Body') {
    const s=slide.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
    s.text=value;s.text.style={typeface:'Arial',fontSize:`${pt}pt`,bold,color,alignment:align,
      verticalAlignment:'middle',insets:{left:name==='Title'?3:2,right:2,top:0,bottom:0},wrap:'none'};return s;
  }
  function panel(letter,label,x,y,w=568) {
    text(`(${letter})`,x,y,40,28,15,true,'left',C.blue);
    text(label,x+42,y,w-42,28,15,false,'left',C.ink,'Panel heading');
  }
  return {slide,text,panel};
}

function scatter(slide,left,series,min,max,major,rows,title,width=568) {
  return slide.charts.add('scatter',{
    position:{left,top:210,width,height:420},series,scatterOptions:{style:'lineWithMarkers',varyColors:false},hasLegend:false,
    chartFill:C.white,chartLine:{fill:'none',width:0},plotAreaFill:C.white,plotAreaLine:{fill:'none',width:0},
    xAxis:{min,max,majorUnit:major,numberFormatCode:'0.00;-0.00;0',
      title:{text:title,textStyle:{typeface:'Arial',fontSize:'12pt',fill:C.ink}},
      textStyle:{typeface:'Arial',fontSize:'11pt',fill:C.gray},line:{fill:C.rule,width:1},majorGridlines:null,minorGridlines:null},
    yAxis:{min:.5,max:rows+.5,majorUnit:1,tickLabelPosition:'none',
      textStyle:{typeface:'Arial',fontSize:'11pt',fill:C.ink},line:{fill:'none',width:0},majorGridlines:null,minorGridlines:null}
  });
}

export async function figureFive({presentation,input}) {
  if(presentation.slides.items.length!==(input.replace?6:4))throw new Error('Unexpected deck size for Figure 5');
  const {slide,text,panel}=canvas(presentation,input.replace?4:undefined);
  text('Figure 5. Frozen 2025 test performance and destination context',48,21,1184,37,20,true,'left',C.ink,'Title');
  panel('a','Frozen model lineup',48,91);
  panel('b','Declared paired contrasts',664,91);
  text('Normalized rate MAE, point estimates only',90,128,526,25,11,false,'left',C.gray);
  text('Paired differences with 95% confidence intervals',706,128,526,25,11,false,'left',C.gray);
  slide.shapes.add({geometry:'ellipse',name:'Athlete-cluster key',position:{left:706,top:169,width:8,height:8},fill:C.blue,line:{fill:C.blue,width:1}});
  text('Athlete cluster',723,158,166,27,10.5,false,'left',C.gray);
  slide.shapes.add({geometry:'rect',name:'Destination-school-cluster key',position:{left:908,top:169,width:8,height:8},fill:C.teal,line:{fill:C.teal,width:1}});
  text('Destination-school cluster',925,158,305,27,10.5,false,'left',C.gray);
  text('Model',66,174,202,25,11,true,'left',C.gray);
  text('S',552,174,64,25,11,true,'right',C.gray);
  const meanSeries=input.models.map((m,i)=>({name:`${m.label}: row guide`,xValues:[.65,.90],values:[5-i,5-i],
    marker:{symbol:'none'},line:{fill:'#EEF2F5',width:1}}));
  input.models.forEach((m,i)=>{
    const isTree=m.key.includes('tree')||m.key==='secondary';
    const color=m.key==='persistence'?C.baseline:isTree?C.teal:C.blue;
    meanSeries.push({name:m.label,xValues:[m.score],values:[5-i],marker:{symbol:m.key==='persistence'?'diamond':isTree?'square':'circle',size:7,fill:color},line:{fill:'none',width:0}});
    text(m.label.replace(' (primary)','').replace(' (secondary)',''),66,238+i*71,212,27,12);
    if(i<2)text(i===0?'Primary':'Secondary',66,265+i*71,212,21,9.5,false,'left',color);
    text(m.score.toFixed(4),552,238+i*71,64,27,11.5,i===0,'right',m.key==='persistence'?C.gray:color);
  });
  const means=scatter(slide,286,meanSeries,.65,.90,.05,5,'S (lower is better)',250);
  const series=[{name:'No difference',xValues:[0,0],values:[.5,3.5],line:{fill:C.rule,width:1.2,style:'dashed'},marker:{symbol:'none'}}];
  for(const [g,color,symbol,offset] of [['athlete',C.blue,'circle',.075],['destination',C.teal,'square',-.075]]) {
    input.comparisons.forEach((row,i)=>series.push({name:`${row.label}, ${g}: 95% CI`,xValues:row.groups[g].interval,
      values:[3-i+offset,3-i+offset],line:{fill:color,width:2},marker:{symbol:'none'}}));
    series.push({name:`${g} point differences`,xValues:input.comparisons.map(r=>r.groups[g].difference),
      values:[3+offset,2+offset,1+offset],line:{fill:'none',width:0},marker:{symbol,size:7,fill:color}});
  }
  const paired=scatter(slide,664,series,-.04,.02,.02,3,'Δ S (first model − second model)');
  input.comparisons.forEach((r,i)=>{
    text(r.label,684,225+i*120.7,400,25,11);
    text(r.groups.athlete.difference.toFixed(4).replace('-','−'),1098,225+i*120.7,122,25,11,false,'right',C.gray);
  });
  text('All three declared paired 95% intervals include zero under both cluster groupings',48,655,1184,27,12,false,'center');
  text('2025 test: 432 audited positive-GP rate pairs across 106 destinations. Both GRUs are pretrained. Primary/secondary roles stay fixed.',48,705,1184,21,9.5,false,'left',C.gray);
  text('Means of seed-specific errors, not ensemble errors. Context contrasts compare selected pipelines and are descriptive, without multiplicity adjustment.',48,731,1184,21,9.5,false,'left',C.gray);
  if(!input.replace)slide.speakerNotes.text=input.notes;
  await presentation.render({slide:4});
  return {slide:slide.toSnapshot().aid,charts:[means.toSnapshot().aid,paired.toSnapshot().aid]};
}

export async function figureSix({presentation,input}) {
  if(presentation.slides.items.length!==(input.replace?6:5))throw new Error('Unexpected deck size for Figure 6');
  const {slide,text,panel}=canvas(presentation,input.replace?5:undefined);
  text('Figure 6. Prediction errors in football units',48,21,1184,37,20,true,'left',C.ink,'Title');
  text('Mean absolute error (MAE) on the audited 2025 regular-season cohort',48,72,1184,27,12,false,'left',C.gray);
  const specs={QB:{count:'Pass attempts / game',yards:'Passing yards / game',max:[15,100],step:[5,25]},
    RB:{count:'Carries / game',yards:'Rushing yards / game',max:[8,40],step:[2,10]},
    WR:{count:'Receptions / game',yards:'Receiving yards / game',max:[2,25],step:[.5,5]},
    TE:{count:'Receptions / game',yards:'Receiving yards / game',max:[1,12],step:[.2,4]}};
  const charts=[];
  for(const [i,item] of input.positions.entries()) {
    const left=i%2===0?48:664;const top=i<2?127:410;const spec=specs[item.position];
    panel('abcd'[i],`${item.position}   (n = ${item.n})`,left,top);
    for(const [ti,target] of ['count','yards'].entries()) {
      const x=left+ti*284;
      text(spec[target],ti===0?x+88:x+10,top+36,ti===0?182:260,25,11.5,false,'center');
      const models=[...item.models].reverse();
      const values=models.map(m=>m[`${target}_mae`]);
      const chart=slide.charts.add('bar',{
        position:{left:x,top:top+65,width:280,height:187},
        categories:models.map(m=>m.label),
        series:[{name:`${item.position}: ${spec[target]} MAE`,values,
          valuesFormatCode:ti===0?'0.00':'0.0',fill:C.blue,
          points:[{idx:0,fill:C.baseline},{idx:1,fill:C.teal},{idx:2,fill:C.blue}]}],
        barOptions:{direction:'bar',grouping:'clustered',gapWidth:155},hasLegend:false,
        chartFill:C.white,chartLine:{fill:'none',width:0},plotAreaFill:C.white,plotAreaLine:{fill:'none',width:0},
        xAxis:{tickLabelPosition:ti===0?'nextTo':'none',textStyle:{typeface:'Arial',fontSize:'10pt',fill:C.ink},line:{fill:'none',width:0},majorGridlines:null},
        yAxis:{min:0,max:spec.max[ti],majorUnit:spec.step[ti],numberFormatCode:ti===0&&spec.max[ti]<=2?'0.0':'0',
          textStyle:{typeface:'Arial',fontSize:'9.5pt',fill:C.gray},line:{fill:C.rule,width:1},majorGridlines:null},
        dataLabels:{showValue:true,position:'outEnd',numberFormatCode:ti===0?'0.00':'0.0',
          textStyle:{typeface:'Arial',fontSize:'10pt',fill:C.ink}}
      });
      charts.push(chart.toSnapshot().aid);
    }
  }
  text('GRU: primary pretrained player-only model. Tree: player-only boosted tree. Lower MAE is better. Scales differ by axis.',48,697,1184,24,10.5,false,'left',C.gray);
  text('432 audited positive-GP rate pairs. GRU values average three seed-specific MAEs. Tree and persistence use one deterministic fit/rule.',48,730,1184,21,9.5,false,'left',C.gray);
  if(!input.replace)slide.speakerNotes.text=input.notes;
  await presentation.render({slide:5});
  return {slide:slide.toSnapshot().aid,charts};
}

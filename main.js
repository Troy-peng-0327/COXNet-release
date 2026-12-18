'use strict';
const $ = selector => document.querySelector(selector);
const $$ = selector => [...document.querySelectorAll(selector)];
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
function switcher(id, change) {
  const buttons = $$(id + ' button');
  for (const button of buttons) {
    button.addEventListener('click', () => {
      for (const other of buttons) other.setAttribute('aria-pressed', other === button);
      change(button.dataset.key, button.textContent);
    });
  }
}

const menu = $('#menu');
function toggleMenu(open) {
  $('#sections').classList.toggle('open', open);
  menu.setAttribute('aria-expanded', open);
}
menu.onclick = () => toggleMenu(!$('#sections').classList.contains('open'));
document.addEventListener('click', e => { if (!menu.contains(e.target)) toggleMenu(false); });
document.addEventListener('keydown', e => { if (e.key === 'Escape') toggleMenu(false); });
const links = $$('nav a');
function trackScroll() {
  const max = document.documentElement.scrollHeight - innerHeight;
  const progress = max > 0 ? Math.min(1, Math.max(0, scrollY / max)) : 0;
  $('#progress').style.transform = 'scaleX(' + progress + ')';
  const active = progress > .998 ? links.at(-1) : links.filter(a => $(a.hash).getBoundingClientRect().top < 155).at(-1);
  links.forEach(a => a === active ? a.setAttribute('aria-current','location') : a.removeAttribute('aria-current'));
}
addEventListener('scroll', trackScroll, {passive:true});
addEventListener('resize', trackScroll);
addEventListener('load', trackScroll);

// Two offset grids follow the alignment motif of the paper.
const layers=$('#layers'), ctx=layers.getContext('2d');
let frame,visible=false,last=-100;
function draw(t) {
  const w=layers.clientWidth, h=layers.clientHeight, dpr=Math.min(devicePixelRatio,2);
  if(layers.width!==Math.round(w*dpr)||layers.height!==Math.round(h*dpr)) {
    layers.width=Math.round(w*dpr);layers.height=Math.round(h*dpr);
  }
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,w,h);
  for(const side of [0,1]){
    ctx.save();
    if(side){ctx.translate(w,0);ctx.scale(-1,1)}
    const reach=Math.min(w*.37,650);
    const mask=ctx.createLinearGradient(0,0,reach,0);
    const rgb=side?'186,112,39':'0,125,94';
    mask.addColorStop(0,'rgba('+rgb+',.29)');
    mask.addColorStop(.7,'rgba('+rgb+',.065)');
    mask.addColorStop(1,'rgba('+rgb+',0)');
    ctx.globalAlpha=w<780 ? .27 : .84;
    ctx.strokeStyle=mask;
    ctx.lineWidth=.85;
    for(let i=0;i<2;i++){
      ctx.save();
      const shift=i*(12+10*Math.sin(t/3400+side));
      const size=i?38:76;
      ctx.translate(-20+shift,side?216+shift:248-shift);
      ctx.transform(1,-.38,.8,.44,0,0);
      for(let j=-11;j<12;j++){
        ctx.beginPath();
        ctx.moveTo(-162,j*size);ctx.lineTo(500,j*size);
        ctx.moveTo(j*size,-420);ctx.lineTo(j*size,440);
        ctx.stroke();
      }
      ctx.restore();
    }
    const marks=[[.12,127,11],[.35,193,21],[.21,307,14],[.5,91,9],[.62,267,13],[.10,387,20],[.49,348,8]];
    marks.forEach(([u,y,s],j)=>{
      const x=u*reach;
      const yy=y+(side?Math.sin(j*8)*42:0);
      const offset=4+3.6*Math.cos(t/2600+j);
      ctx.strokeStyle='rgba('+rgb+','+(.81-u)+')';
      ctx.lineWidth=1.4;
      ctx.strokeRect(x,yy,s,s);
      ctx.strokeStyle=side?'#00755a55':'#bc6a2655';
      ctx.strokeRect(x+offset,yy-offset,s,s);
      ctx.fillStyle='rgba('+rgb+',.55)';
      ctx.fillRect(x+s/2-1.6,yy+s/2-1.6,3.2,3.2);
    });
    ctx.restore();
  }
}
function tick(t){
  if(t-last>60){draw(t);last=t}
  if(visible&&!reduced.matches)frame=requestAnimationFrame(tick);
}
function refresh(){
  cancelAnimationFrame(frame);draw(0);
  if(visible&&!reduced.matches)frame=requestAnimationFrame(tick);
}
new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;refresh()}).observe(layers);
reduced.addEventListener('change',refresh);
addEventListener('resize',refresh);

// Pixel extents in the original comparison plates (Figures 5, 6 and 7).
const plates={
  people:{name:'RGBTDronePerson',fig:5,file:'rgbtdroneperson',height:1359,x:[65,1133,1666],width:527,rows:[[5,417],[434,417],[862,417]],scenes:['Low light','Clutter','Occlusion']},
  aerial:{name:'VTUAV-det',fig:6,file:'vtuav-det',height:698,x:[66,1136,1679],width:499,rows:[[7,282],[315,282]],scenes:['Clutter','Occlusion']},
  rescue:{name:'NII-CU',fig:7,file:'nii-cu',height:877,x:[74,1137,1668],width:520,rows:[[10,384],[408,384]],scenes:['Tiny objects','Occlusion']}
};
let dataset='people',scene=0;
function renderExamples(){
  const item=plates[dataset], [top,height]=item.rows[scene];
  $('#scene').innerHTML=item.scenes[scene]+'<small>'+(scene+1)+' / '+item.scenes.length+'</small>';
  $('#falsePositive').hidden=dataset!=='rescue';
  $$('.frame').forEach((el,i)=>{
    const im=el.querySelector('img');
    im.src='assets/'+item.file+'-detections.webp';
    im.alt=item.name+' · '+item.scenes[scene]+' · '+el.textContent;
    el.style.setProperty('--ratio',item.width+'/'+height);
    im.style.width=(2201/item.width*100)+'%';
    im.style.left=(-item.x[i]/item.width*100)+'%';
    im.style.top=(-top/height*100)+'%';
  });
}
switcher('#sets',key=>{dataset=key;scene=0;renderExamples()});
function moveScene(step){
  const n=plates[dataset].rows.length;
  scene=(scene+step+n)%n;
  renderExamples();
}
$('#prev').onclick=()=>moveScene(-1);
$('#nextScene').onclick=()=>moveScene(1);
renderExamples();

switcher('#stages',key=>{
  $('#diagram').dataset.view=key;
  $('#diagramLabel').textContent={
    network:'Figure 3 · COXNet architecture',
    clfm:'Figure 3b · Cross-Layer Fusion Module (CLFM)',
    dasr:'Figure 3c · Dynamic Alignment and Scale Refinement (DASR)'
  }[key];
});

// A single candidate box and ground truth with equal heights, following Eqs. 9–10.
const dx=$('#dx'),width=$('#boxWidth'),grid=$('#grid');
function geometry(){
  const d=Number(dx.value),w=Number(width.value);
  const x=16+d-w/2;
  const overlap=6*Math.max(0,Math.min(x+w,19)-Math.max(x,13));
  const iou=overlap/(36+6*w-overlap);
  const dc=Math.abs(d)/(6+w),dr=Math.abs(Math.log(w/6));
  const score=Math.exp(-(dc+2*dr+1-iou));
  $('#candidate').setAttribute('x',x);
  $('#candidate').setAttribute('width',w);
  $('#offset').textContent=d+' px';
  $('#widthValue').textContent=w+' px';
  $('#iou').textContent=iou.toFixed(3);
  $('#score').textContent=score.toFixed(3);
}
dx.oninput=width.oninput=geometry;
$('#reset').onclick=()=>{dx.value=2;width.value=6;geometry()};
function drag(e){
  const pt=new DOMPoint(e.clientX,e.clientY).matrixTransform(grid.getScreenCTM().inverse());
  dx.value=Math.round(pt.x-16);geometry();
}
grid.onpointerdown=e=>{grid.setPointerCapture(e.pointerId);drag(e)};
grid.onpointermove=e=>{if(grid.hasPointerCapture(e.pointerId)) drag(e)};
geometry();

// Published results, separate from the checkpoint rerun in the repository.
const tables={
  people:[
    ["Cascade R-CNN","42.47","31.55","31.99","0.00","29.43","37.77","33.61","76.23","11.8"],
    ["RetinaNet","38.92","22.87","23.34","4.69","13.57","32.66","15.77","49.48","19.4"],
    ["FCOS","45.21","29.89","30.71","9.40","22.73","34.87","26.00","78.32","19.2"],
    ["ATSS","53.14","36.24","37.47","16.92","24.16","43.59","24.62","48.73","19.0"],
    ["GFL","56.91","39.74","41.67","12.47","30.23","47.68","26.72","49.22","18.7"],
    ["FCOS w/ RFLA","51.41","38.20","39.45","25.87","30.93","44.31","25.32","110.62","13.9"],
    ["QueryDet","55.16","37.07","37.75","17.89","24.90","44.05","25.52","121.67","12.8"],
    ["TINet","40.34","28.30","28.60","0.00","24.12","34.99","34.97","92.80","13.0"],
    ["CFT","37.32","22.69","22.83","16.72","18.14","27.52","8.14","112.02","10.8"],
    ["HRFuser","33.24","22.23","22.50","0.00","26.73","26.26","23.85","54.17","4.5"],
    ["QFDet","57.34","42.08","44.04","20.27","30.09","50.36","26.78","81.43","14.2"],
    ["QFDet*","61.62","46.72","48.75","22.15","37.91","53.71","28.41","242.82","5.7"],
    ["COXNet","59.01","45.57","47.18","27.37","35.55","52.56","29.74","51.27","17.6"],
    ["COXNet*","62.76","50.04","51.82","23.08","40.10","56.76","30.89","123.59","12.9"]
  ],
  aerial:[
    ["ATSS","21.4","52.7","13.9","5.9","20.8","45.2","25.1"],
    ["GFL","29.8","67.8","22.2","10.3","27.9","55.7","23.6"],
    ["QueryDet","29.5","68.9","20.2","7.8","29.9","53.5","14.6"],
    ["CFT","8.7","29.3","2.4","3.9","8.5","23.4","8.3"],
    ["HRFuser","25.9","55.9","20.1","2.7","27.9","51.9","5.6"],
    ["TINet","26.8","59.4","20.1","1.2","29.0","53.7","14.5"],
    ["QFDet","31.1","70.4","22.9","12.5","20.4","56.8","15.3"],
    ["QFDet*","33.3","75.5","24.2","18.1","32.4","57.2","9.4"],
    ["COXNet","31.5","71.8","23.1","15.3","30.6","56.0","21.2"],
    ["COXNet*","33.5","76.1","25.1","18.6","32.6","56.8","15.0"]
  ],
  rescue:[
    ["ATSS","54.6","95.5","55.0","24.1"],
    ["GFL","61.0","96.7","71.2","19.6"],
    ["CFT","51.2","95.1","58.7","9.2"],
    ["QFDet","58.3","96.7","65.3","17.3"],
    ["QFDet*","63.7","97.6","76.4","10.3"],
    ["COXNet","61.4","98.2","70.5","17.9"],
    ["COXNet*","65.4","97.9","79.6","13.1"]
  ]
};
const columns={
 people:['Method','mAP₂₅','mAP₅₀','Tiny','Tiny 1','Tiny 2','Tiny 3','Small','GFLOPs','FPS'],
 aerial:['Method','mAP','mAP₅₀','mAP₇₅','Small','Medium','Large','FPS'],
 rescue:['Method','mAP','mAP₅₀','mAP₇₅','FPS']
};
const findings={
 people:'Table I · COXNet* reaches 50.04% mAP₅₀ at 12.9 FPS. The size columns report mAP₅₀ for each group.',
 aerial:'Table II · COXNet* reaches 33.5% mAP and 76.1% mAP₅₀. The size columns report mAP for each group.',
 rescue:'Table III · COXNet* reaches 65.4% mAP. The standard COXNet variant has the highest mAP₅₀ at 98.2%.'
};
let activeSet='people',complete=false;
function renderTable(){
 const key=activeSet;
 $('#finding').textContent=findings[key];
 const rows=tables[key].filter(row=>complete||['QFDet','QFDet*','COXNet','COXNet*'].includes(row[0]));
 $('#metrics').setAttribute('aria-label',plates[key].name+' detection results');
 $('#metrics').innerHTML='<thead><tr>'+columns[key].map(c=>'<th scope="col">'+c+'</th>').join('')+'</tr></thead><tbody>'+
 rows.map(row=>'<tr class="'+(row[0].startsWith('COXNet')?'ours':'')+'">'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody>';
 $('.table-wrap').scrollLeft=0;
 $('#chart').hidden=key!=='people';
 $('#allMethods').textContent=complete?'Show selected methods':'Show all '+tables[key].length+' methods';
 $('#allMethods').setAttribute('aria-expanded',complete);
}
switcher('#benchmarks',key=>{activeSet=key;renderTable()});
$('#allMethods').onclick=()=>{complete=!complete;renderTable()};
renderTable();

const modal=$('#lightbox'),viewport=$('.viewport');
function openFigure(title,node){
 $('#modalHeading').textContent=title;
 viewport.classList.remove('full');
 viewport.replaceChildren(node);
 modal.showModal();
 viewport.scrollTo(0,0);
}
function fullImage(title,src){
 const img=new Image();
 img.alt=title;img.src=src;
 openFigure(title,img);
}
$$('.frame').forEach(el=>el.onclick=()=>{
 const img=el.querySelector('img');
 const crop=document.createElement('div');
 crop.className='crop';
 crop.style.setProperty('--ratio',el.style.getPropertyValue('--ratio'));
 crop.append(img.cloneNode(true));
 openFigure(img.alt,crop);
});
$('#plate').onclick=()=>{
 const item=plates[dataset];
 fullImage('Figure '+item.fig+' · '+item.name,$('.frame img').src);
};
$$('.enlarge').forEach(el=>el.onclick=()=>fullImage(el.dataset.title,el.dataset.file||el.querySelector('img').src));
$('#close').onclick=()=>modal.close();
modal.onclick=e=>{
 const r=modal.getBoundingClientRect();
 if(e.target===modal&&(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom))modal.close();
};
function zoom(e){
 const subject=viewport.firstElementChild,rect=subject.getBoundingClientRect();
 const x=e.clientX?(e.clientX-rect.left)/rect.width:.5;
 const y=e.clientY?(e.clientY-rect.top)/rect.height:.5;
 if(viewport.classList.toggle('full')){
   viewport.scrollLeft=x*subject.clientWidth-viewport.clientWidth/2;
   viewport.scrollTop=y*subject.clientHeight-viewport.clientHeight/2;
 }else viewport.scrollTo(0,0);
}
viewport.onclick=zoom;
viewport.onkeydown=e=>{if(e.key==='Enter')zoom(e)};

let resetCopy;
$('#copyBib').onclick=async()=>{
  const text=$('#bib').textContent;
  let ok=false;
  try {await navigator.clipboard.writeText(text);ok=true;}
  catch {
    const range=document.createRange(),selection=getSelection();
    range.selectNodeContents($('#bib'));
    selection.removeAllRanges();selection.addRange(range);
    ok=document.execCommand('copy');
    if(ok) selection.removeAllRanges();
  }
  $('#copyBib span').textContent=ok?'Copied!':'Select and copy';
  clearTimeout(resetCopy);
  resetCopy=setTimeout(()=>$('#copyBib span').textContent='Copy BibTeX',2300);
};

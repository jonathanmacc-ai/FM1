// Warm wrapped diffuse transmission approximates shallow skin scattering.
const skinTransmission={value:0};
function softenSkin(m){
  const compile=m.onBeforeCompile,key=m.customProgramCacheKey();
  m.customProgramCacheKey=()=>key+'-skin70';
  m.onBeforeCompile=function(shader,renderer){
    compile.call(this,shader,renderer);
    shader.uniforms.skinAmount=skinTransmission;
    shader.fragmentShader='uniform float skinAmount;\n'+shader.fragmentShader.replace('#include <opaque_fragment>',`
      vec3 warm=vec3(1.,.38,.20)*diffuseColor.rgb;
      float edge=1.-clamp(dot(normal,normalize(vViewPosition)),0.,1.);
      float back=clamp(dot(-normal,mat3(viewMatrix)*normalize(vec3(-.25,.88,-.41)))+.32,0.,1.);
      outgoingLight+=skinAmount*warm*(.028+.19*back)*(.45+edge*edge);
      #include <opaque_fragment>`);
  };
}
function faceFinish(m) {
  // The source scan includes highlights from the old frames. Sample the adjacent
  // cheek at the rim so highlights now come from the independent lens assembly.
  m.roughness=.74;
  m.onBeforeCompile=s=>{
    s.fragmentShader=s.fragmentShader.replace('#include <map_fragment>',`
      vec2 uvSkin=vMapUv;
      vec2 mm=(uvSkin-vec2(.50893,7.3516))*vec2(233.596,-233.596)-vec2(0.,1625.);
      vec2 r=vec2(abs(mm.x)-31.,mm.y);
      float d=length(r/vec2(25.,22.));
      vec3 skin=texture2D(map,uvSkin).rgb;
      float rimZone=(1.-smoothstep(.08,.28,abs(d-1.)))*smoothstep(5.,14.,abs(mm.x));
      float lid=length((r-vec2(0.,8.))/vec2(16.,5.));
      rimZone*=smoothstep(.91,1.45,lid);
      float temple=smoothstep(44.,55.,abs(mm.x))*(1.-smoothstep(2.,9.,abs(mm.y-12.)));
      float cheek=smoothstep(34.,48.,abs(mm.x))*(1.-smoothstep(6.,20.,abs(mm.y+52.)));
      vec2 offset=normalize(r+vec2(.01,.01))*vec2(sign(mm.x),-1.)*.045;
      vec3 border=texture2D(map,uvSkin+offset).rgb;
      vec3 fill=texture2D(map,uvSkin+vec2(0.,.048)).rgb;
      vec3 inner=texture2D(map,uvSkin-offset*.59).rgb;
      skin=mix(skin,mix(inner,border,.54),rimZone*.88);
      vec2 px=vec2(1.5/1024.,0.);
      vec3 blur=.25*(texture2D(map,uvSkin+px).rgb+texture2D(map,uvSkin-px).rgb+
        texture2D(map,uvSkin+px.yx).rgb+texture2D(map,uvSkin-px.yx).rgb);
      skin+=.39*(skin-blur)*(1.-smoothstep(.78,1.28,lid));
      skin=mix(skin,fill,temple*.95);
      skin=mix(skin,texture2D(map,uvSkin-vec2(0.,.061)).rgb,cheek*.78);
      diffuseColor.rgb*=skin;`);
  };
}

import * as T from './three.module.min.js';

// Empty for self-contained Pages builds. Set to a public, versioned R2 directory
// ending in / after uploading and verifying the model files. No credentials.
const assetRoot = '';
function fetchAsset(path, options) {
  const url = new URL(path, assetRoot || import.meta.url);
  return fetch(url, {...options, credentials: 'omit'});
}

const host = document.querySelector('main');
const status = document.querySelector('#status');
const caption = document.querySelector('#place');
const mobile = matchMedia('(pointer:coarse), (max-width:800px)').matches;

function attribute(json, binary, index) {
  const a = json.accessors[index];
  const v = json.bufferViews[a.bufferView];
  const types = {5120: Int8Array, 5121: Uint8Array, 5122: Int16Array,
    5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array};
  const lengths = {SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4};
  const size = lengths[a.type];
  const C = types[a.componentType];
  const offset = (v.byteOffset ?? 0) + (a.byteOffset ?? 0);
  if (v.byteStride && v.byteStride !== size * C.BYTES_PER_ELEMENT) {
    throw new Error('Unsupported interleaved buffer');
  }
  const values=new C(binary,offset,a.count*size);
  if(a.pack){
    const [lo,scale]=a.pack,out=new Float32Array(values.length);
    for(let i=0;i<out.length;i++)out[i]=lo[i%size]+scale[i%size]*values[i];
    return new T.BufferAttribute(out,size);
  }
  return new T.BufferAttribute(values,size,a.normalized);
}

async function loadModel() {
  const encoded = document.querySelector('#scene-data')?.textContent;
  if (encoded) {
    const bytes = atob(encoded);
    const raw = new Uint8Array(bytes.length);
    for (let i = 0; i < bytes.length; i++) raw[i] = bytes.charCodeAt(i);
    return raw;
  }
  const fast=mobile||new URLSearchParams(location.search).has('lite');
  const url=typeof DecompressionStream==='undefined'?'shop44-raw.bin':fast?'shop44.bin':'scene24.bin?v=25';
  const response=await fetchAsset(url);
  if (!response.ok) throw new Error('Model download failed');
  if(response.body&&typeof DecompressionStream!=='undefined'){
    const [probe,data]=response.body.tee(),reader=probe.getReader();
    const {value}=await reader.read();reader.cancel().catch(()=>{});
    if(value?.[0]===31){
      return new Uint8Array(await new Response(data.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
    }
    return new Uint8Array(await new Response(data).arrayBuffer());
  }
  const bytes=new Uint8Array(await response.arrayBuffer());
  if(bytes[0]===31&&bytes[1]===139){
    const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }
  return bytes;
}

async function model(raw,actor=false) {
  const header = new DataView(raw.buffer);
  const jsonBytes = header.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(raw.subarray(20, 20 + jsonBytes)));
  const binary = raw.buffer.slice(28 + jsonBytes);
  const filtering = {9728: T.NearestFilter, 9729: T.LinearFilter,
    9984: T.NearestMipmapNearestFilter, 9985: T.LinearMipmapNearestFilter,
    9986: T.NearestMipmapLinearFilter, 9987: T.LinearMipmapLinearFilter};
  const wrapping = {33071: T.ClampToEdgeWrapping, 33648: T.MirroredRepeatWrapping,
    10497: T.RepeatWrapping};
  const images = [];
  for (let index=0; index<json.images.length; index++) {
    const image = json.images[index];
    const view = json.bufferViews[image.bufferView];
    const blob = new Blob([new Uint8Array(binary,view.byteOffset ?? 0,view.byteLength)], {type:image.mimeType});
    let bitmap;
    if(!actor&&typeof createImageBitmap==='function'){try{bitmap=await createImageBitmap(blob)}catch{}}
    if(!bitmap){
      bitmap=new Image();bitmap.src=URL.createObjectURL(blob);
      try{await bitmap.decode()}finally{URL.revokeObjectURL(bitmap.src)}
    }
    images.push(bitmap);
    if(mobile&&index%12===11)await new Promise(resolve=>setTimeout(resolve,0));
    if (index%6 === 0) status.textContent = '載入材質 ' + Math.round((index+1)*100/json.images.length) + '%';
  }
  // The actor materials reference the same source image and sampler.
  // Reuse a single GPU allocation within each actor, keeping face UVs separate.
  const textureCache=new Map();
  const textures = json.textures.map(data => {
    const key=data.source+':'+(data.sampler??'default');
    if(actor&&textureCache.has(key))return textureCache.get(key);
    const tex = new T.Texture(images[data.source]);
    const sampler = json.samplers?.[data.sampler] ?? {};
    tex.flipY = false;
    tex.colorSpace = T.SRGBColorSpace;
    tex.wrapS = wrapping[sampler.wrapS] ?? T.RepeatWrapping;
    tex.wrapT = wrapping[sampler.wrapT] ?? T.RepeatWrapping;
    tex.minFilter = filtering[sampler.minFilter] ?? T.LinearMipmapLinearFilter;
    tex.magFilter = filtering[sampler.magFilter] ?? T.LinearFilter;
    tex.anisotropy = mobile ? 2 : 8;
    tex.needsUpdate = true;
    if(actor)textureCache.set(key,tex);
    return tex;
  });
  const mats = json.materials.map(mat => {
    const p = mat.pbrMetallicRoughness ?? {};
    const rgba = p.baseColorFactor ?? [1, 1, 1, 1];
    const m = new T.MeshStandardMaterial({
      color: new T.Color().setRGB(...rgba.slice(0, 3)),
      map: textures[p.baseColorTexture?.index] ?? null,
      roughness: p.roughnessFactor ?? 1,
      metalness: p.metallicFactor ?? 1,
      transparent: mat.alphaMode === 'BLEND',
      opacity: rgba[3],
      side: mat.doubleSided ? T.DoubleSide : T.FrontSide,
      depthWrite: mat.alphaMode !== 'BLEND',
      alphaTest: mat.alphaMode === 'MASK' ? (mat.alphaCutoff ?? .5) : 0,
      emissive: new T.Color().setRGB(...(mat.emissiveFactor ?? [0, 0, 0])),
      emissiveIntensity: mat.extensions?.KHR_materials_emissive_strength?.emissiveStrength ?? 1,
      envMapIntensity: .60,
    });
    m.name = mat.name ?? '';
    // Keep chipped plaster visible without turning the broad ceiling into soot.
    if(m.name==='Old painted concrete'){
      m.onBeforeCompile=shader=>{
        shader.fragmentShader=shader.fragmentShader.replace('#include <map_fragment>',`
          #include <map_fragment>
          diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.43,.41,.38),.58);`);
      };
    }
    if(m.name.includes('restored face'))faceFinish(m);
    if(mat.extras?.fit!=null)fitPortrait(m,textures[mat.extras.fit],Number(m.name.slice(0,2))-1);
    if(/face and hands|restored face/i.test(m.name)||mat.extras?.fit!=null)softenSkin(m);
    return m;
  });
  const attribs = {POSITION: 'position', NORMAL: 'normal', TEXCOORD_0: 'uv', TEXCOORD_1: 'uv1', COLOR_0: 'color', _SLEEVE:'sleeve'};
  const meshes = json.meshes.map(data => {
    const group = new T.Group();
    for (const primitive of data.primitives) {
      const geo = new T.BufferGeometry();
      for (const [key, val] of Object.entries(primitive.attributes)) {
        if (attribs[key]) geo.setAttribute(attribs[key], attribute(json, binary, val));
      }
      if (primitive.indices !== undefined) geo.setIndex(attribute(json, binary, primitive.indices));
      if (!geo.attributes.normal) geo.computeVertexNormals();
      group.add(new T.Mesh(geo, mats[primitive.material]));
    }
    return group;
  });
  const nodes = json.nodes.map(data => {
    const ob = data.mesh === undefined ? new T.Group() : meshes[data.mesh].clone();
    ob.name = data.name ?? '';
    ob.userData.layout=data.extras?.layout;
    if (data.translation) ob.position.fromArray(data.translation);
    if (data.rotation) ob.quaternion.fromArray(data.rotation);
    if (data.scale) ob.scale.fromArray(data.scale);
    if (data.matrix) new T.Matrix4().fromArray(data.matrix).decompose(ob.position, ob.quaternion, ob.scale);
    return ob;
  });
  json.nodes.forEach((data, i) => data.children?.forEach(j => nodes[i].add(nodes[j])));
  const group = new T.Group();
  for (const i of json.scenes[json.scene ?? 0].nodes) group.add(nodes[i]);
  return group;
}

const pos = (x, y, z) => new T.Vector3(x, z, -y);
const cycleOffset=.51;
const roadBikes=new Map();
const liftSetback=1.408;
const ridePos=(q,x,z=0)=>[q.x+x*Math.cos(q.a)+z*Math.sin(q.a),q.z-x*Math.sin(q.a)+z*Math.cos(q.a)];
function showCycle(b,q){
  b.display=q;
  const {bike,shadow,wheels,crank,pedals,head}=b;
  const lean=q.lean||0,spin=-(q.d||0)/b.radius,pedal=-(q.d||0)/.53;
  bike.position.set(q.x,b.height(lean)+(q.lift||0),q.z);
  shadow.scale.setScalar(1+1.1*(q.lift||0));
  bike.rotation.set(lean,q.a,0,'YXZ');
  shadow.position.set(q.x,-.245,q.z);shadow.rotation.y=q.a;
  for(const wheel of wheels){
    wheel.rotation.set(0,wheel===wheels[0]?q.steer||0:0,spin,'YXZ');
  }
  head.rotation.y=q.steer||0;
  if(b.stand){
    const deployed=!q.lift&&Math.abs(lean)<.001&&(!q.mode||q.mode==='off'&&q.mount<.15||q.mode==='on'&&q.mount<.15);
    b.stand.rotation.z=deployed?0:-1.42;
  }
  crank.rotation.z=pedal;
  for(const p of pedals)p.rotation.z=-pedal;
}
// Old storyboard frames used the original wall position and just a grip timer.
function showBike(b,t=0){
  showCycle(b,{...b.home,lean:b.angle*(1-T.MathUtils.smoothstep(t,.44,1.20))});
}
function resetBikes(){for(const b of roadBikes.values())showCycle(b,b.base)}
function bikePlacement(){
  return Object.fromEntries([...roadBikes].map(([k,b])=>[k,b.base]));
}
function restoreBikes(data){
  for(const [k,b] of roadBikes)b.base=data?.[k]||b.home;
  resetBikes();
}
function sampleRide(a,b,t){
  if(!a||!b||a.kind!==b.kind)return a;
  const result={...a};
  for(const key of ['x','z','a','d','lean','steer','mount','grip','speed','lift','bend','weight','first','second','toeA','toeB']){
    result[key]=T.MathUtils.lerp(a[key]||0,b[key]||0,t);
  }
  return result;
}
function bikeCoords(q,x,z){
  const dx=x-q.x,dz=z-q.z,c=Math.cos(q.a),s=Math.sin(q.a);
  return [dx*c-dz*s,dx*s+dz*c];
}
function inBike(q,x,z,pad){
  const [u,v]=bikeCoords(q,x,z);
  const cargo=q.kind==='cargo';
  const width=cargo?(u<-.22?.409:.305):Math.abs(u-.43)<.21?.225:.127;
  return u>-(cargo?1.13:.84)-pad&&u<(cargo?.902:.844)+pad&&Math.abs(v)<width+pad;
}
const parkedCycles=[
  {kind:'giant',x:-2.79,z:2.556},
  {kind:'wine',x:-4.64,z:2.595},
  {kind:'cargo',x:-6.77,z:2.431}
].map(bike=>({...bike,x:bike.x+cycleOffset}));
const views = {
  bike:innerWidth<innerHeight
    ?[pos(-1.47,-.60,1.48),pos(-3.55,-2.52,.38),'左邊欄杆 · 三部車',68]
    :[pos(-4.52,-.32,1.02),pos(-4.72,-2.50,.32),'左邊欄杆 · 三部車',T.MathUtils.radToDeg(2*Math.atan(1.42/Math.max(1.12,innerWidth/innerHeight)))],
  giant:[pos(-2.19,-.61,.77),pos(-2.79,-2.55,.29),'紅白 GIANT',mobile?62:42],
  wine:[pos(-4.19,-.56,.75),pos(-4.65,-2.59,.26),'酒紅單車',mobile?62:42],
  cargo:[pos(-5.20,-.47,.859),pos(-6.51,-2.425,.236),'青綠送貨三輪車',mobile?55:43],
  delivery:[pos(-5.345,-2.426,.449),pos(-5.967,-2.431,.22),'三輪車 · 送貨紙箱',mobile?74:49],
  profileTrike:[pos(-6.573,-.31,.335),pos(-6.573,-2.431,.27),'三輪車 · 側面',mobile?62:42],
  front: [pos(0,-2.64,1.00), pos(0,1.33,1.02), '街市走廊', mobile?77:61],
  sign: [pos(0,-2.58,2.06), pos(0,-.215,3.015), '門口招牌', 49],
  inside: [pos(.15,.43,1.57), pos(.15,4.04,1.48), '舖內'],
  rear: [pos(.816,5.375,1.58),pos(.802,.514,1.48), '由舖尾望出去'],
  saw: [pos(.752,3.075,1.34),pos(.161,3.892,1.25),'帶鋸機'],
  corner:[pos(.68,2.49,1.48),pos(-1.746,3.878,1.443),'招牌同掣箱轉角',73],
  background:[pos(.777,.49,1.224),pos(.69,5.448,1.415),'門口望舖尾',41],
  staff:[pos(.23,1.65,1.67),pos(-1.008,4.06,1.042),'店員身後黑邊雪櫃',56],
  bend:[pos(.36,2.336,1.68),pos(.54,4.419,1.12),'斜角通道',70],
  swing:[pos(-5.72,-1.74,1.26),pos(-8.07,-1.74,.93),'雙向推門',61],
  tables:[pos(.025,2.968,1.02),pos(1.624,2.986,.705),'兩張獨立枱',62],
  tap:[pos(.557,2.36,1.58),pos(1.673,2.65,.9),'洗手盤同水龍頭',48],
  entrance: [pos(.31,1.204,1.76), pos(1.47,1.146,.61), '門口擺位', 81],
  calendar:[pos(-1.07,-.445,1.695),pos(-2.01,.549,1.69),'月曆同付款海報',42],
  sundries:[pos(-.64,-.445,1.29),pos(-1.621,.287,.958),'門口摺枱同膠籃',48],
  drawers:[pos(-.25,.291,.696),pos(-1.13,.659,.54),'磅檯櫃桶',60],
  dial:[pos(-.833,.471,1.455),pos(-1.477,.579,1.143),'機械磅近鏡',41],
  slicer:[pos(.24,2.903,1.452),pos(1.836,3.048,1.523),'切肉機同藍喉',64],
  signs:[pos(2.805,-1.383,1.08),pos(4.72,-1.272,1.07),'𨋢口指示牌',78],
  chair: [pos(.53,-.92,1.22),pos(1.672,.416,.5),'白色辦公椅',53],
  step: [pos(.04,-2.54,.895),pos(.02,.15,.43),'門口一級',75],
  lift: [pos(1.94,-1.73,1.06),pos(4.85+liftSetback,-1.73,1.00),'街市升降機',56],
  profile: [pos(.86,-1.6,.69),pos(.1,-.30,.12),'門級側面',59],
  scale: [pos(-.51,.36,1.56),pos(-1.62,.67,1.059),'磅同錢兜',48],
  gap: [pos(.803,3.36,1.56),pos(.782,5.34,.92),'舖尾通道',65],
  stool: [pos(.72,.92,1.24), pos(1.464,.912,.43), '門口木凳', 45],
  fish: [pos(.87,1.39,1.94), pos(1.598,1.694,.73), '魚蛋凍櫃', 53],
  trays: [pos(.297,2.267,1.88),pos(-.415,2.356,.69), '肉件同托盤', 54],
  cartons: [pos(.505,2.264,1.50),pos(-.105,2.547,.791), '盒裝貨', 34],
  cuts: [pos(.314,1.493,1.86),pos(-.632,1.55,.72), '袋裝肉件', 54],
  chests: [pos(.23,.34,1.63), pos(.04,1.72,.78), '橫身凍櫃', 61],
  lip: [pos(.382,1.103,1.15),pos(.036,1.32,.71), '凍櫃邊同漆面', 45],
  lid: [pos(-.436,3.014,1.73),pos(-1.55,2.894,.85), '實蓋凍櫃', 48],
  uprights: [pos(.795,3.581,1.375),pos(.862,5.78,1.419), '舖尾雪櫃', 56],
  equipment: [pos(0.43,4.376,1.12), pos(1.19,4.376,1.12), '朝西嘅雙門雪櫃', 89],
  latch: [pos(0.619,4.566,1.536), pos(1.202,4.707,1.536), '外拉門柄同碌仔扣', 31],
  cards: [pos(1.098,3.144,1.73),pos(1.632,3.951,1.551), '雪櫃貨品紙', 36],
  calculator: [pos(-.843,.594,1.686),pos(-1.270,.856,.96), '計數機', 17.5],
  table: [pos(-0.72,-.74,1.26), pos(-1.43,.10,.56), '門口小摺枱', 58],
  chinese: [pos(.61,1.02,1.207), pos(2.04,1.10,1.49), '門邊中文貨品紙', 44],
  clock: [pos(-.7,3.084,1.704),pos(-.744,4.273,1.704), '掛鐘同玻璃面', 20],
  clockSide: [pos(.275,3.485,1.58),pos(-.744,4.273,1.704), '掛鐘銀框', 20],
  english: [pos(-1.009,3.035,1.415),pos(-1.15,4.305,1.375), '後牆英文貨品紙', 42],
  lamp: [pos(-0.03,1.38,1.43), pos(-0.78,1.906,1.734), '凍櫃上面嘅紅燈', 38],
  cord: [pos(-0.09,1.42,1.94), pos(-0.81,1.874,1.893), '紅燈吊線同線圈', 20],
  vents: [pos(-0.03,1.75,2.047), pos(-0.78,1.906,1.615), '燈罩頂部散熱孔', 29],
  yellow: [pos(-0.23,.288,1.555), pos(-1.523,.59,1.827), '磅枱黃燈', 26],
  fittings: [pos(-.28,2.97,1.678),pos(-1.137,4.24,1.51), '掣箱同貨品紙', 77],
  basket: [pos(-1.031,2.975,1.466),pos(-1.806,4.156,1.055), '細籃同紙箱', 49],
  ties: [pos(-.29,2.87,1.91), pos(-1.986,3.17,2.32), '索帶同燈管', 49],
  board: [pos(-.806,3.087,1.55),pos(-1.833,4.279,1.49), '掣箱同明喉', 43],
  plugs: [pos(.213,3.107,1.61),pos(-.341,4.24,1.557), '掛鐘旁嘅插頭同掛袋', 38],
  roof: [pos(.32,-.50,1.55), pos(.01,1.41,2.79), '天花走線同吊燈', 64],
  hose: [pos(0.78,2.675,1.765), pos(1.5,2.735,1.885), '切肉機旁嘅藍喉同掛線', 52],
};
for(const name of ['bike','giant','wine','cargo','delivery','profileTrike']){
  for(const point of views[name].slice(0,2))point.x+=cycleOffset;
}
// Coordinates in metres from the centre of the entrance, positive Y into the stall.
// Keys and integer mm/degrees form the portable FM1-23 layout format.
const doors={lift:0,hold:0};
// West double-action door. A leaf is a finite segment hinged at the jamb.
// Tangents from each hinge to the walker's collision disc bound its rotation.
const gate={x:-8.079,z:1.74,span:.818,length:.813,radius:.23,limit:Math.PI/2};
const leaves=[-1,1].map(side=>({side,angle:0,speed:0}));
function leafClearance(leaf,x,z,r=gate.radius){
  const u=x-gate.x,v=gate.span+leaf.side*(z-gate.z);
  const along=Math.max(0,Math.min(gate.length,u*Math.sin(leaf.angle)+v*Math.cos(leaf.angle)));
  return Math.hypot(u-along*Math.sin(leaf.angle),v-along*Math.cos(leaf.angle))-r;
}
function hingeRange(leaf,bodies){
  let low=-gate.limit,high=gate.limit;
  for(const {x,z} of bodies){
    const u=x-gate.x,v=gate.span+leaf.side*(z-gate.z);
    const d=Math.hypot(u,v),r=gate.radius,l=gate.length;
    if(d>=l+r||v<=-r)continue;
    if(d<=r)return null;
    // Once the body rounds the free edge, contact moves from face to tip.
    const half=d*d<=l*l+r*r?Math.asin(r/d):Math.acos(Math.min(1,(d*d+l*l-r*r)/(2*d*l)));
    const bearing=Math.atan2(u,v);
    if(leaf.angle<bearing)high=Math.min(high,bearing-half);
    else low=Math.max(low,bearing+half);
  }
  return low<=high?[low,high]:null;
}
function gateContact(bodies,dt){
  let changed=false;
  for(const leaf of leaves){
    const range=hingeRange(leaf,bodies);
    if(!range)continue;
    const [min,max]=range;
    const before=leaf.angle;
    // A damped closer acts only toward rest. No motor or proximity trigger.
    const k=5.6,decay=Math.exp(-k*dt),v=leaf.speed+k*before;
    const next=(before+v*dt)*decay;
    leaf.angle=Math.min(max,Math.max(min,next));
    leaf.speed=leaf.angle===next?(leaf.speed-k*v*dt)*decay:0;
    if(Math.abs(leaf.angle)+Math.abs(leaf.speed)<.0002&&min<=0&&max>=0){
      leaf.angle=0;leaf.speed=0;
    }
    changed=changed||before!==leaf.angle;
  }
  return changed;
}
// End west door physics
const definitions = {
  chair:['白色辦公椅',1.672,0.416,.58,.58,41.83],
  stool:['木凳連水樽',1.464,0.912,.348,.348],
  fish:['門口魚蛋櫃',1.598,1.694,1.025,.67,270],
  meat:['中央肉櫃',-.768,1.548,.807,1.74,270],
  lid:['實蓋櫃連紙箱',-1.543,2.717,.83,1.391],
  staff:['店員身後黑邊雪櫃',-1.06,3.88,1.74,.807],
  trays:['托盤玻璃櫃',-.438,2.381,1.27,.754],
  rear:['舖尾大雪櫃',.959,5.914,1.767,.71],
  upright:['雙層直櫃',1.593,4.377,.75,.831],
  saw:['鋸肉機連枱',.161,3.892,.39,.54,90],
  machine:['切肉機連獨立枱',1.613,3.353,.66,.686],
  tap:['洗手盤連龍頭',1.613,2.629,.66,.7175],
  counter:['磅枱',-1.565,0.719,.943,.644],
  fold:['門口摺枱',-1.434,.1,.828,.473],
  ladder:['木梯',-1.879,1.652,.338,.364],
  scale:['磅',-1.499,0.556,.307,.222,3.54,true],
  cash:['黃色錢兜',-1.686,0.914,.169,.16,0,true],
  west:['左牆',-2.05,2.23,.02,4.46],
  east:['右牆',2.05,3.245,.02,6.49],
  north:['舖尾牆',.895,6.49,2.31,.02],
  boardWall:['貨品表牆',-1.003,4.407,2.1,.14],
  angleWall:['斜角外牆',-.179,5.421,2.168,.14,90],
  calculator:['CASIO 計數機',-1.27,0.856,.138,.196,75.63,true],
};
const items = Object.entries(definitions).map(([id,[name,x,y,w,h,angle=0,small=false]])=>
  ({id,name,x,y,w,h,angle,small,x0:x,y0:y,r:0,parts:[]}));
for(const p of items)p.wall=['west','east','north','boardWall','angleWall'].includes(p.id);
const cast=[
  ['Ray',-.40,.59],['Zoe',.47,.95],['James',.94,-.61],['Jon',-.94,-.61]
].map(([name,x,y],i)=>({id:'actor'+(i+1),name,x,y,x0:x,y0:y,w:.52,h:.33,r:0,angle:0,pose:0,actor:true,parts:[],small:false,wall:false}));
items.push(...cast);

// A left hand with separated index and middle fingers. Dimensions in mm.
// Palm and curled fingers are solid geometry visible from either side.
function peaceHand(index,thumb=false){
  const group=new T.Group(),position=[],normal=[],tri=[];
  const skin=new T.MeshStandardMaterial({color:[0xb97c60,0xe3b392,0xc98c6c,0xe2af8e][index],roughness:.68,side:T.DoubleSide});
  function loft(points,radii,palm=false){
    const path=new T.CatmullRomCurve3(points.map(p=>new T.Vector3(...p)),false,'centripetal');
    const rings=(points.length-1)*5,cols=16,base=position.length/3;
    let axis=new T.Vector3(1,0,0);
    for(let i=0;i<=rings;i++){
      const t=i/rings,o=path.getPoint(t),tangent=path.getTangent(t);
      axis.addScaledVector(tangent,-axis.dot(tangent)).normalize();
      const deep=new T.Vector3().crossVectors(tangent,axis).normalize();
      const k=Math.min(points.length-2,Math.floor(i/5)),u=i/5-k;
      const r=T.MathUtils.lerp(radii[k],radii[k+1],u);
      for(let j=0;j<cols;j++){
        const theta=j*Math.PI*2/cols;
        const v=o.clone().addScaledVector(axis,r*Math.cos(theta)).addScaledVector(deep,r*(palm?.53:1)*Math.sin(theta));
        position.push(...v.toArray());
        if(i){
          const a=base+(i-1)*cols+j,b=base+(i-1)*cols+(j+1)%cols;
          tri.push(a,b,a+cols,b,b+cols,a+cols);
        }
      }
    }
  }
  if(thumb){
    // Wrist, thenar pad and closed palm. Four separate arcs fold inwards.
    loft([[0,-12,-39],[0,-7,-23],[0,-3,-4],[4,1,24],[6,4,46],[6,5,60],[6,6,69]],
         [4,29,35,38,36,27,0]);
    for(let j=0;j<4;j++){
      const y=34-j*21,r=12.2-j*.72,h=60-j*3;
      loft([[20,y-5,23],[25,y-2,h-11],[18,y,h+4],[0,y+1,h+7],[-19,y+1,h+5],[-33,y,h-3],[-32,y-2,h-18],[-22,y-4,h-26],[-15,y-6,h-27]],
        [r,r,r*.99,r*.96,r*.91,r*.85,r*.82,r*.71,0]);
    }
    loft([[1,1,2],[13,16,14],[16,36,22],[16,55,29],[17,75,35],[21,90,39],[22,98,39],[22,102,39]],
         [20,21,17,14,13,11.5,8,0]);
  }else{
  loft([[0,-34,0],[0,-15,0],[0,4,0],[0,28,0],[0,57,0],[0,75,0],[0,84,0],[0,88,0]],[3,31,32,39,42,37,26,0],true);
  loft([[-26,62,0],[-30,86,0],[-39,116,-2],[-46,137,-1],[-49,149,1],[-50,154,1],[-50,157,1]],[12,11,10,9,8,6,0]);
  loft([[-7,65,0],[-6,90,0],[-1,122,0],[5,149,0],[8,165,1],[9,170,1],[9,173,1]],[12,11,10.5,9,8,6,0]);
  loft([[11,60,1],[14,83,6],[15,92,19],[14,82,32],[12,62,33],[10,55,28],[9,53,23]],[12,11,10.5,10,9.5,8,0]);
  loft([[28,53,1],[32,75,6],[33,82,16],[31,75,28],[28,59,30],[26,51,27],[25,48,23]],[11,10,9.5,9,8,6,0]);
  loft([[-15,16,3],[-29,32,14],[-25,45,27],[-9,51,36],[9,55,42],[16,57,42],[20,58,41]],[15,16,14,12,11,8,0]);
  }
  const geo=new T.BufferGeometry();
  geo.setAttribute('position',new T.Float32BufferAttribute(position,3));geo.setIndex(tri);geo.computeVertexNormals();
  group.add(new T.Mesh(geo,skin));group.scale.setScalar(index===1?.0009:.001);
  group.name=thumb?'Thumbs up':'V sign';group.visible=false;
  return group;
}

// Skin each portrait in its common metric rest space. Bind accessories to the
// same bones as the body so the watch, cap, lettering and laces follow along.
// Repeating threads in garment space, independent of the colour atlas and skinning.
const yarnMaps=new Map();
// The same bind-space weave is used for the moving costume and portrait stills.
function fabricKind(name,bag=false){
  return bag?'canvas':/pique/i.test(name)?'pique':/denim|twill|chinos/i.test(name)?'twill':
    /flannel/i.test(name)?'flannel':/fleece/i.test(name)?'fleece':'cotton';
}
function weaveMap(kind){
  if(yarnMaps.has(kind))return yarnMaps.get(kind);
  const n=512,data=new Uint8Array(n*n*4),tau=Math.PI*2;
  let seed=3849;
  const noise=()=>((seed=Math.imul(1664525,seed)+1013904223>>>0)/4294967296-.5);
  for(let j=0;j<n;j++)for(let i=0;i<n;i++){
    const u=i*tau/n,v=j*tau/n;
    const x=u*16+.14*Math.sin(6*v)+.11*Math.sin(4*u+v),y=v*16+.15*Math.sin(3*u+2*v);
    const a=Math.cos(2*x),b=Math.cos(2*y),over=Math.cos(x)*Math.cos(y);
    const knit=.46*a+.42*Math.cos(2*y-1.42*Math.sin(2*x))+.12*b;
    const fuzz=noise()+.33*Math.sin(73*u+9*v+2*Math.sin(v*41));
    let h=knit;
    if(kind==='pique')h=.73*knit+.29*Math.cos(x*.5)*Math.cos(y);
    if(kind==='canvas')h=.34*(a+b)+.4*over;
    if(kind==='twill')h=.24*(a+b)+.53*Math.cos(x-y+.29*Math.sin(x+y));
    if(kind==='flannel')h=.23*(a+b)+.32*over+.23*Math.sin(x-y)+.22*fuzz;
    if(kind==='fleece')h=.36*knit+.59*fuzz+.12*Math.sin(x*.5+y);
    const off=4*(j*n+i),grain=.9*Math.sin(4*u+7*v)+.7*Math.sin(7*u-5*v);
    data[off]=T.MathUtils.clamp(128+86*h+fuzz*42,0,255);
    data[off+1]=T.MathUtils.clamp(128+grain*39+noise()*64,0,255);
    data[off+2]=T.MathUtils.clamp(128+fuzz*95-53*h,0,255);
    data[off+3]=255;
  }
  const tex=new T.DataTexture(data,n,n);
  tex.wrapS=tex.wrapT=T.RepeatWrapping;tex.minFilter=T.LinearMipmapLinearFilter;
  tex.magFilter=T.LinearFilter;tex.generateMipmaps=true;tex.anisotropy=mobile?2:8;tex.needsUpdate=true;
  yarnMaps.set(kind,tex);return tex;
}
function garment(base,bag,shirt){
  const m=base.clone();
  if(bag)m.color.set(base.name==='Soft nylon'?0x454343:0x373738);
  m.roughness=bag?.78:.91;m.metalness=0;
  const kind=fabricKind(m.name,bag);
  const pitch={canvas:12,pique:15,twill:22,flannel:18,fleece:18,cotton:17}[kind];
  m.customProgramCacheKey=()=>'fiber76-'+kind+'-'+shirt;
  m.onBeforeCompile=shader=>{
    shader.uniforms.yarn={value:weaveMap(kind)};
    shader.uniforms.pitch={value:pitch};
    const varying='varying vec3 clothP, clothN;\n';
    shader.vertexShader=varying+shader.vertexShader.replace('#include <begin_vertex>',
      '#include <begin_vertex>\n clothP=position;clothN=normal;');
    shader.fragmentShader=varying+'uniform sampler2D yarn;uniform float pitch;\n'+shader.fragmentShader
      .replace('#include <map_fragment>',`#include <map_fragment>
        vec3 w=pow(abs(normalize(clothN)),vec3(4.));
        w/=max(.001,w.x+w.y+w.z);
        vec3 p=clothP*pitch;
        vec3 fiber=w.x*texture2D(yarn,p.zy).rgb+w.y*texture2D(yarn,p.xz).rgb+w.z*texture2D(yarn,p.xy).rgb-vec3(.502);
        float thread=fiber.r;
        diffuseColor.rgb*=1.+thread*${bag?'1.21':'.82'}+.117*fiber.g;
        float relief=thread*${bag?'.00072':'.00038'}+.00032*fiber.g;
        ${shirt?`
        float y=clothP.y, x=clothP.x;
        float sleeve=smoothstep(.16,.224,abs(x));
        float waist=exp(-pow(abs(y-.981)*8.,2.));
        float elbow=exp(-pow(abs(y-1.095)*10.,2.));
        float slope=y+.027*sin(x*16.+1.)+.17*clothP.z+.004*sin(35.*x+18.*y);
        float crease=sin(91.*slope+2.*sin(35.*y+13.*x))*.67+.33*sin(144.*slope+7.*x);
        float fold=mix(waist,elbow,sleeve)*crease;
        relief+=fold*.00225;
        diffuseColor.rgb*=1.+.072*fold;`:''}
      `)
      .replace('#include <roughnessmap_fragment>', '\n#include <roughnessmap_fragment>\n roughnessFactor=clamp(roughnessFactor+.19*fiber.b+.055*fiber.g,.52,.99);')
      .replace('#include <normal_fragment_maps>',`#include <normal_fragment_maps>
        vec3 dx=dFdx(-vViewPosition),dy=dFdy(-vViewPosition);
        vec3 ax=cross(dy,normal),ay=cross(normal,dx);
        float det=dot(dx,ax);
        vec3 grad=(dFdx(relief)*ax+dFdy(relief)*ay)*sign(det)/max(abs(det),1.e-10);
        normal=normalize(normal-grad/max(1.,length(grad)*2.));`);
  };
  return m;
}
// Bent lenses sit just below the top rim, with a soft moving strip reflection.
function fitPortrait(m,atlas,index){
  const [scale,u,v,eye,chin,center]=[
    [4.03438,.54078,6.89491,1.617,1.490,-.008],[4.16003,.51821,6.88062,1.563,1.448,-.004],
    [4.28088,.50893,7.35160,1.634,1.514,-.002],[4.13422,.52585,7.12077,1.634,1.518,-.005]
  ][index];
  m.customProgramCacheKey=()=>'fit53-'+index;
  m.roughness=.74;
  m.onBeforeCompile=s=>{
    s.uniforms.faceTexture={value:atlas};
    s.uniforms.projectSkin={value:new T.Vector3(u,v,scale)};
    s.uniforms.faceCenter={value:new T.Vector3(center,eye,chin)};
    const vec='varying vec3 bindPos;\n';
    s.vertexShader=vec+s.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\n bindPos=position;');
    s.fragmentShader=vec+'uniform sampler2D faceTexture;uniform vec3 projectSkin, faceCenter;\n'+s.fragmentShader.replace('#include <map_fragment>',`#include <map_fragment>
      vec2 faceUV=projectSkin.xy+bindPos.xy*vec2(1.,-1.)*projectSkin.z;
      float fx=abs(bindPos.x-faceCenter.x);
      float fy=bindPos.y-faceCenter.y;
      float width=mix(.038,.077,smoothstep(-.119,-.055,fy));
      float mask=(1.-smoothstep(width-.022,width,fx))*smoothstep(.026,.069,bindPos.z);
      mask*=smoothstep(-.005,.018,bindPos.y-faceCenter.z)*(1.-smoothstep(.022,.043,fy));
      diffuseColor.rgb=mix(diffuseColor.rgb,texture2D(faceTexture,faceUV).rgb,mask);`);
  };
}

// Remove only the disconnected remnants of the scanned spectacles. Their
// silhouette and baked highlights otherwise sit above the live temples.
function clearOldTemples(g){
  const p=g.attributes.position,ix=g.index.array,root=Int32Array.from({length:p.count},(_,i)=>i);
  function id(i){
    while(root[i]!==i)i=root[i]=root[root[i]];
    return i;
  }
  for(let i=0;i<ix.length;i+=3){
    const a=id(ix[i]);
    root[id(ix[i+1])]=a;root[id(ix[i+2])]=a;
  }
  const keep=new Uint8Array(p.count);
  for(let i=0;i<p.count;i++){
    const x=Math.abs(p.getX(i)),y=p.getY(i),z=p.getZ(i);
    if(x<.070||x>.083||y<1.623||y>1.642||z<-.037||z>.024)keep[id(i)]=1;
  }
  g.setIndex(new T.BufferAttribute(ix.filter(i=>keep[id(i)]),1));
}
function addLenses(neck){
  const mat=new T.MeshPhysicalMaterial({color:0xbbd8ec,roughness:.095,metalness:0,
    transparent:true,opacity:.046,depthWrite:false,envMapIntensity:1.15,ior:1.49});
  mat.onBeforeCompile=s=>{
    s.fragmentShader=s.fragmentShader.replace('#include <opaque_fragment>',`
      vec3 eyeDir=normalize(vViewPosition);
      vec3 r=inverseTransformDirection(reflect(-eyeDir,normal),viewMatrix);
      float strip=1.-smoothstep(.008,.068,abs(r.y+.16*r.x-.105));
      float edge=pow(1.-abs(dot(eyeDir,normal)),3.);
      diffuseColor.a+=.045*strip+.14*edge;
      outgoingLight+=vec3(.44,.56,.70)*(strip*.22+edge*.6);
      #include <opaque_fragment>`);
  };
  for(const side of [-1,1]){
    const geo=new T.CircleGeometry(1,48,0,Math.PI*2);
    const pos=geo.attributes.position;
    for(let i=0;i<pos.count;i++){
      const x=pos.getX(i),y=pos.getY(i);
      pos.setXYZ(i,.027*x*(1+.115*y),.023*y,.003*y-.0015*(x*x+y*y)-.006*x*side);
    }
    // The normals give a smooth highlight across the lens.
    const normal=geo.attributes.normal;
    for(let i=0;i<pos.count;i++)normal.setXYZ(i,pos.getX(i)*4.6,pos.getY(i)*6.4-.04,1);
    geo.normalizeNormals();
    const acetate=new T.MeshStandardMaterial({color:0xd4bda7,roughness:.26,metalness:.15,transparent:true,opacity:.48});
    function rim(points,radius,loop=false){
      const path=new T.CatmullRomCurve3(points.map(p=>new T.Vector3(side*p[0],p[1]-1.48,p[2]-.011*T.MathUtils.smoothstep(p[0],.008,.061))),loop);
      neck.add(new T.Mesh(new T.TubeGeometry(path,loop?64:20,radius,10,loop),acetate));
    }
    rim([[.006,1.633,.104],[.014,1.645,.106],[.034,1.648,.106],[.056,1.644,.104],[.061,1.633,.102],[.056,1.613,.100],[.043,1.603,.1],[.026,1.602,.1],[.012,1.611,.1]],.00188,true);
    rim([[.059,1.634,.103],[.069,1.635,.093],[.074,1.635,.048],[.076,1.639,.021],[.075,1.641,.009],[.074,1.626,-.010]],.00165);
    if(side>0)rim([[-.008,1.634,.104],[0,1.637,.106],[.008,1.634,.104]],.0016);
    const lens=new T.Mesh(geo,mat);
    lens.position.set(side*.033,1.625-1.48,.096);
    lens.renderOrder=2;neck.add(lens);
  }
}
function addFasteners(source){
  const material=new T.MeshStandardMaterial({color:0xb7aca0,metalness:.64,roughness:.33});
  const box=new T.BoxGeometry(1,1,1).toNonIndexed(),p=box.attributes.position,xyz=[],norm=[];
  function detail(x,y,z,w,h,d){
    for(let i=0;i<p.count;i++){
      xyz.push(x+w*p.getX(i),y+h*p.getY(i),z+d*p.getZ(i));
      norm.push(...box.attributes.normal.array.subarray(3*i,3*i+3));
    }
  }
  for(let row=0;row<2;row++){
    const z=.196-row*.013;
    for(let n=-54;n<=54;n++){
      const dx=n*.00164;
      detail(.023+dx,.91+.035*row+.006*(dx/.095)**2+(n%2?.00092:-.00092),z,.00139,.00247,.00162);
    }
    const x=-.049+.134*row,y=.913+.035*row;
    detail(x,y,z+.001,.008,.006,.004);
    detail(x,y-.005,z+.003,.0024,.009,.002);
  }
  const g=new T.BufferGeometry();
  g.setAttribute('position',new T.Float32BufferAttribute(xyz,3));
  g.setAttribute('normal',new T.Float32BufferAttribute(norm,3));
  source.add(new T.Mesh(g,material));
  xyz.length=norm.length=0;
  // Short stitches follow the inset edge of the pocket and the rectangular badge.
  for(const [x,y,z,w,h] of [[.023,.887,.19515,.171,.061],[.032,.874,.19715,.074,.018]]){
    for(const side of [-1,1]){
      const count=Math.round(w/.003);
      for(let n=1;n<count;n++)detail(x+w*(n/count-.5),y+side*h/2,z,.00182,.00036,.00036);
      for(let n=.002;n<h;n+=.003)detail(x+side*w/2,y+n-h/2,z,.00036,.00182,.00036);
    }
  }
  const seams=new T.BufferGeometry();
  seams.setAttribute('position',new T.Float32BufferAttribute(xyz,3));
  seams.setAttribute('normal',new T.Float32BufferAttribute(norm,3));
  source.add(new T.Mesh(seams,new T.MeshStandardMaterial({color:0x847870,roughness:.9})));
  box.dispose();
}
function flowingTips(m,sway){
  const hair=m.clone();
  hair.customProgramCacheKey=()=>'jonTips76';
  hair.roughness=.64;
  hair.onBeforeCompile=shader=>{
    shader.uniforms.breeze=sway;
    const fibers='varying vec3 hairP;\n';
    shader.fragmentShader=fibers+shader.fragmentShader.replace('#include <color_fragment>',`#include <color_fragment>
      float strand=atan(hairP.x+.004,.006-hairP.z)*71.+.9*sin(39.*hairP.y+hairP.x*15.);
      float fade=1.-smoothstep(.28,1.38,fwidth(strand));
      diffuseColor.rgb*=.89+fade*(.16*sin(strand)+.09*sin(strand*2.3)+.046*cos(strand*3.9));`);
    shader.vertexShader=fibers+'uniform vec3 breeze;\n'+shader.vertexShader.replace('#include <begin_vertex>',`#include <begin_vertex>
      hairP=position;
      float tip=1.-smoothstep(1.47,1.605,position.y);
      float phase=position.x*15.+position.z*13.;
      transformed.x+=tip*tip*(breeze.x+.0016*sin(phase+breeze.z));
      transformed.z+=tip*tip*(breeze.y+.0013*cos(phase+breeze.z));
    `);
  };
  return hair;
}
// Move the roots into the lining before rigging. The lower locks remain free.
function tuckCapHair(geo){
  const a=geo.attributes.position;
  for(let i=0;i<a.count;i++){
    const x=a.getX(i),y=a.getY(i),z=a.getZ(i);
    const back=T.MathUtils.smoothstep(-z,.005,.086);
    const t=T.MathUtils.smoothstep(y,1.559-.036*back,1.63-.039*back);
    const k=1-.32*t;
    const ear=T.MathUtils.smoothstep(y,1.505,1.602)*T.MathUtils.smoothstep(z,-.076,.022);
    a.setXYZ(i,(x+.004)*(k-.055*ear)-.004,y,(z-.006)*k+.006-.045*ear);
  }
  geo.computeVertexNormals();
}
// A shared, curved midpoint for each edge. Freeze open edges at material
// boundaries to keep the cuffs, collar, face patch and accessories attached.
function refineSurface(g){
  const p=g.attributes.position,n=g.attributes.normal,ix=g.index.array;
  const edges=new Map(),links=[],counts=[],tri=new Uint32Array(ix.length*4);
  function edge(i,j){
    const a=Math.min(i,j),b=Math.max(i,j),key=a*p.count+b;
    let m=edges.get(key);
    if(m===undefined){m=counts.length;edges.set(key,m);links.push(a,b);counts.push(0)}
    counts[m]++;return m+p.count;
  }
  for(let i=0;i<ix.length;i+=3){
    const a=ix[i],b=ix[i+1],c=ix[i+2],d=edge(a,b),e=edge(b,c),f=edge(c,a);
    tri.set([a,d,f,d,b,e,f,e,c,d,e,f],i*4);
  }
  const total=p.count+counts.length;
  for(const [key,attr] of Object.entries(g.attributes)){
    const size=attr.itemSize,arr=attr.array,out=new arr.constructor(total*size);
    out.set(arr);
    for(let m=0;m<counts.length;m++){
      const a=links[m*2]*size,b=links[m*2+1]*size,k=(p.count+m)*size;
      for(let j=0;j<size;j++)out[k+j]=(arr[a+j]+arr[b+j])*.5;
    }
    g.setAttribute(key,new T.BufferAttribute(out,size,attr.normalized));
  }
  const q=g.attributes.position,delta=new T.Vector3(),na=new T.Vector3(),nb=new T.Vector3(),mid=new T.Vector3();
  for(let m=0;m<counts.length;m++){
    if(counts[m]!==2)continue;
    const a=links[2*m],b=links[2*m+1];
    na.fromBufferAttribute(n,a);nb.fromBufferAttribute(n,b);
    if(na.dot(nb)<.67)continue;
    delta.fromBufferAttribute(p,b).sub(mid.fromBufferAttribute(p,a));
    mid.fromBufferAttribute(q,p.count+m);
    const offset=na.multiplyScalar(-delta.dot(na)).addScaledVector(nb,delta.dot(nb)).multiplyScalar(.105).clampLength(0,.0014);
    mid.add(offset);q.setXYZ(p.count+m,mid.x,mid.y,mid.z);
  }
  g.setIndex(new T.BufferAttribute(tri,1));g.normalizeNormals();
}
// The scan assigned some chino triangles to the striped shirt. Move the
// connected side patches back without touching either animated sleeve.
function tailorHem(source){
  let top,pants;
  source.traverse(o=>{
    if(o.material?.name.includes('Striped pique'))top=o.geometry;
    if(o.material?.name.includes('Cotton chinos'))pants=o.geometry;
  });
  if(!top?.attributes.sleeve||!pants)return;
  const {position:p,sleeve}=top.attributes,ix=top.index.array;
  const keep=[],append=[],extra=[],ids=new Map();
  function remap(i){
    if(!ids.has(i))ids.set(i,pants.attributes.position.count+extra.push(i)-1);
    return ids.get(i);
  }
  for(let i=0;i<ix.length;i+=3){
    const a=ix[i],b=ix[i+1],c=ix[i+2];
    if(Math.max(sleeve.getX(a),sleeve.getX(b),sleeve.getX(c))<64&&
      (p.getY(a)+p.getY(b)+p.getY(c))/3<.895)append.push(remap(a),remap(b),remap(c));
    else keep.push(a,b,c);
  }
  for(const [name,attr] of Object.entries(pants.attributes)){
    const n=attr.itemSize,out=new attr.array.constructor((attr.count+extra.length)*n);
    out.set(attr.array);
    extra.forEach((id,i)=>out.set(top.attributes[name].array.subarray(id*n,id*n+n),(attr.count+i)*n));
    pants.setAttribute(name,new T.BufferAttribute(out,n,attr.normalized));
  }
  top.setIndex(keep);
  pants.setIndex([...pants.index.array,...append]);
}
// Dimensions in millimetres, fitted on the two ankle centres of each scan.
// The toe side breaks higher than the heel. Turn the edge under the fabric
// instead of exposing the irregular triangle boundary at the shoe collar.
function trouserBreak(g,index){
  const p=g.attributes.position,sm=T.MathUtils.smoothstep,mix=T.MathUtils.lerp;
  const [left,right,cz,rx,rz,low,high]=[
    [107,120,-62,67,82,51,64],[112,110,-49,73,83,54,78],
    [132,132,-34,84,105,49,79],[118,111,-45,76,94,47,79]
  ][index];
  for(let i=0;i<p.count;i++){
    const x=p.getX(i)*1000,y=p.getY(i)*1000,z=p.getZ(i)*1000;
    if(y>560)continue;
    const side=Math.sign(x),cx=side*(x<0?left:right);
    let X=x,Y=y,Z=z;
    if(index===1){
      const t=sm(y,130,210)*(1-sm(y,365,560))*.69;
      const a=Math.atan2(z+57,(x-cx));
      X=mix(x,cx+71*Math.cos(a),t);
      Z=mix(z,-57+68*Math.sin(a),t);
    }
    const a=Math.atan2((z-cz)/rz,(x-cx)/rx),s=Math.sin(a),c=Math.cos(a);
    const toe=sm(s,-.15,1);
    const hem=low+(high-low)*toe+1.7*Math.sin(3*a+side);
    const start=index===1?103:118;
    const amount=1-sm(y,start,index===1?210:178);
    const fold=sm(y,start-13,start);
    const ripple=1.4*Math.cos(4*a+.04*y)+1.2*Math.sin(a*6-.08*y);
    const radius=ripple+1.1*Math.exp(-Math.pow((y-start-4)/2,2))-9*(1-fold);
    const curve=v=>Math.sign(v)*Math.pow(Math.abs(v),.86);
    X=mix(X,cx+curve(c)*(rx+radius),amount);
    Z=mix(Z,cz+curve(s)*(rz+radius)+toe*5,amount);
    Y=mix(Y,hem+Math.max(0,y-start)+5*(1-fold),amount);
    p.setXYZ(i,X*.001,Y*.001,Z*.001);
  }
  g.computeVertexNormals();
}
// Low-cut trail runners. Each cross section describes the back-to-toe
// distance, half-width, toe rocker and height of the mesh upper in mm.
function trailShoes(source){
  const profile=[[-129,0,7,36],[-125,24,4,43],[-114,42,1,57],[-89,49,0,122],[-54,49,0,128],[-18,46,1,122],[17,47,1,104],[49,51,0,84],[84,54,0,68],[116,50,2,56],[143,39,8,48],[156,22,14,46],[160,0,17,42]];
  const parts=new Map();
  function add(geo,tint){
    if(!parts.has(tint))parts.set(tint,[[],[],[]]);
    const [points,normals,indices]=parts.get(tint),offset=points.length/3;
    if(!geo.attributes.normal)geo.computeVertexNormals();
    for(const x of geo.attributes.position.array)points.push(x);
    for(const x of geo.attributes.normal.array)normals.push(x);
    for(const i of geo.index.array)indices.push(i+offset);
    geo.dispose();
  }
  const sole=0x222124,rubber=0x383737,trim=0x635d55,sand=0xab9f8c,mesh=0x817768;
  for(const s of [-1,1]){
    const at=(x,y,z)=>new T.Vector3((s*((s>0?111:118)+.085*(z+43))+x)*.001,y*.001,z*.001);
    function layer(rows,tint){
      const verts=[],ix=[],n=rows.length;
      for(const [j,[z,w,rock,h]] of profile.entries())for(let i=0;i<n;i++){
        const [width,y]=rows[i],k=j*n+i,l=j*n+(i+1)%n;
        verts.push(...at(w*width,y(h,rock,z),z).toArray());
        if(j)ix.push(k-n,k,l,l,l-n,k-n);
      }
      const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(verts,3));g.setIndex(ix);add(g,tint);
    }
    // The two faces of each sole wrap around a bevel at the tread.
    function band(w,top,bt,tint){
      layer([[-w*.95,bt],[-w,(h,r,z)=>bt(h,r,z)+2],[-w,top],[w,top],[w,(h,r,z)=>bt(h,r,z)+2],[w*.95,bt]],tint);
    }
    band(1.04,(h,r)=>r+13,(h,r)=>r+5,sole);
    band(1.02,(h,r,z)=>r+26+Math.max(0,-z)*.052,(h,r)=>r+12,sand);
    band(1,(h,r,z)=>r+31+Math.max(0,-z)*.05,(h,r,z)=>r+24+Math.max(0,-z)*.05,trim);
    const rows=[];
    for(let j=0;j<=20;j++){
      const a=j*Math.PI/20;
      rows.push([-.984*Math.cos(a),(h,r,z)=>r+24+(Math.max(h,r+33)-r-24)*Math.pow(Math.sin(a),.68)]);
    }
    layer(rows,mesh);
    function line(points,r,tint){
      const path=new T.CatmullRomCurve3(points.map(args=>at(...args)));
      add(new T.TubeGeometry(path,points.length*4,r*.001,7,false),tint);
    }
    for(const dir of [-1,1]){
      // Heel stabiliser, diagonal supports, low mudguard and toe bumper.
      line([[-43,42,-111],[-50,36,-80],[-48,32,-25],[-53,31,63],[-53,32,96],[-41,40,138],[-10,45,158],[0,45,159]].map(([x,y,z])=>[x*dir,y,z]),5,rubber);
      for(const z of [-34,-4,26,56,86]){
        const y=98-.45*z;
        line([[dir*50,32,z-29],[dir*51,43,z-16],[dir*44,y*.76+2,z+3],[dir*28,y,z+15]],3.3,trim);
      }
      line([[dir*42,31,-107],[dir*48,47,-77],[dir*44,54,-49],[dir*38,67,-17],[dir*24,92,25]],3.4,sand);
      for(let i=0;i<4;i++){
        const z=33+i*17,h=95-i*9;
        line([[dir*25,h-6,z],[-dir*2,h+2,z+8],[-dir*24,h-14,z+17]],1.32,sole);
      }
      for(let j=0;j<14;j++){
        const z=-112+18*j;
        const block=new T.BoxGeometry(.041,.008,.012);
        block.rotateY(dir*.41*(z>0?1:-1));block.translate(...at(dir*23,4+Math.max(0,z-108)*.24,z).toArray());add(block,sole);
      }
    }
    line([[0,88,50],[0,82,59],[0,80,65]],5,rubber);
  }
  for(const [color,[p,n,i]] of parts){
    const g=new T.BufferGeometry();
    g.setAttribute('position',new T.Float32BufferAttribute(p,3));g.setAttribute('normal',new T.Float32BufferAttribute(n,3));g.setIndex(i);
    const m=new T.MeshStandardMaterial({color,roughness:.79,side:T.DoubleSide});m.name='Trail runner';
    source.add(new T.Mesh(g,m));
  }
}

function rigActor(source,index){
  if(index===1)tailorHem(source);
  const visual=new T.Group(),bones=[],size=index===1?.954:1;
  function joint(parent,x,y,z=0){
    const b=new T.Bone();b.position.set(x*size,y*size,z);
    if(parent)b.position.sub(parent.getWorldPosition(new T.Vector3()));
    (parent||visual).add(b);bones.push(b);return b;
  }
  const pelvis=joint(null,0,.84),chest=joint(pelvis,0,.87),neck=joint(chest,0,1.48);
  const [ex,ey,ez,wx,wy,wz]=[
    [.214,1.106,-.034,.26,.858,.003],[.188,1.074,-.053,.217,.829,-.026],
    [.21,1.106,-.02,.237,.886,.031],[.204,1.106,-.021,.246,.859,.033]
  ][index];
  const sides=[-1,1].map(s=>{
    const shoulder=joint(chest,s*.167,1.372,-.024),elbow=joint(shoulder,s*ex/size,ey/size,ez);
    const hip=joint(pelvis,s*.09,.82),knee=joint(hip,s*.10,.445);
    return {s,shoulder,elbow,hip,knee};
  });
  for(const side of sides)side.wrist=joint(side.elbow,side.s*wx/size,wy/size,wz);
  for(const side of sides)side.ankle=joint(side.knee,side.s*.103,.115,0);
  visual.updateMatrixWorld(true);
  const skeleton=new T.Skeleton(bones);
  const replaceHand=[];
  for(const side of sides){
    side.thumb=peaceHand(index,true);side.thumb.scale.x*=side.s;side.wrist.add(side.thumb);
    side.sign=peaceHand(index);
    side.sign.scale.x*=side.s;side.wrist.add(side.sign);
  }
  const sway={value:new T.Vector3()};
  if(index===0)addFasteners(source);
  if(index===2)addLenses(neck);
  if(index===3)trailShoes(source);
  source.updateMatrixWorld(true);
  const smooth=T.MathUtils.smoothstep;
  source.traverse(o=>{
    if(!o.isMesh)return;
    const geo=o.geometry.clone().applyMatrix4(o.matrixWorld);
    if(index===2&&o.material.name.includes("face and hands"))clearOldTemples(geo);
    // Blend the socket into the cheek without moving the lids or the bridge.
    if(index===2&&/restored face|face and hands/i.test(o.material.name)){
      const p=geo.attributes.position;
      for(let i=0;i<p.count;i++){
        const x=p.getX(i),y=p.getY(i),z=p.getZ(i);
        const eye=Math.exp(-(((Math.abs(x)-.031)/.020)**2+((y-1.616)/.012)**2));
        p.setZ(i,z-.0037*eye*smooth(z,.038,.062));
        if(o.material.name.includes('restored face')){
          const uv=geo.attributes.uv;
          const under=Math.exp(-(((Math.abs(x)-.031)/.017)**2+((y-1.619)/.008)**2));
          uv.setY(i,uv.getY(i)+.012*under);
        }
      }
    }
    if(index===3&&o.material.name!=='Trail runner'){
      geo.computeBoundingBox();
      if(geo.boundingBox.max.y<.14)return;
    }
    if(index<3&&/Footwear|Graphite rubber|Ivory screen print|Ink blue mesh/i.test(o.material.name)){
      const p=geo.attributes.position;
      for(let i=0;i<p.count;i++){
        const x=p.getX(i),y=p.getY(i),z=p.getZ(i);
        if(y>.125)continue;
        const t=.24*smooth(y,.057,.094)*(1-smooth(z,.026,.082));
        const cx=Math.sign(x)*[.11,.11,.132][index];
        p.setXYZ(i,x+(cx-x)*t,y,z-(z+.04)*t);
      }
    }
    const strands=index===3&&o.parent.name.includes('Hair under cap');
    if(strands)tuckCapHair(geo);
    if(strands||(!mobile&&/knit|hoodie|flannel|denim|twill|cap and hair|cotton/i.test(o.material.name)))refineSurface(geo);
    if(/Denim|Cotton chinos|heavyweight cotton|Cotton twill/i.test(o.material.name))trouserBreak(geo,index);
    const a=geo.attributes.position;
    const idx=new Uint16Array(a.count*4),wt=new Float32Array(a.count*4);
    const watch=/watch|display|side button/i.test(o.parent.name);
    
    const hair=strands||/hair/i.test(o.material.name);
    for(let i=0;i<a.count;i++){
      const x=a.getX(i),u=Math.abs(x),y=a.getY(i)/size,off=i*4,arm=x<0?3:7;
      if(y>1.42){
        const h=hair?1:smooth(y,1.455,1.53);
        idx[off]=1;idx[off+1]=2;wt[off]=1-h;wt[off+1]=h;
      }else{
        const sleeve=watch?1:(geo.attributes.sleeve?.getX(i)??0)/255;
        const bend=smooth(a.getY(i),ey-.072,ey+.072);
        idx[off]=arm;idx[off+1]=arm+1;wt[off]=sleeve*bend;wt[off+1]=sleeve*(1-bend);
        if(sleeve>.999&&a.getY(i)<wy+.05){
          const wrist=watch?0:1-smooth(a.getY(i),wy-.043,wy+.05);
          idx[off]=x<0?11:12;wt[off]=wrist;wt[off+1]=1-wrist;
          continue;
        }
        if(y<.19){
          idx[off]=x<0?13:14;idx[off+1]=arm+3;
          const foot=1-smooth(y,.09,.185);wt[off]=foot;wt[off+1]=1-foot;continue;
        }
        const lower=y<.73;
        const t=lower?smooth(y,.355,.52):smooth(y,.73,.92);
        idx[off+2]=lower?arm+3:arm+2;idx[off+3]=lower?arm+2:1;
        wt[off+2]=(1-sleeve)*(1-t);wt[off+3]=(1-sleeve)*t;
        if(y>.5&&y<.87&&u<.08){
          const middle=(1-smooth(u,0,.08))*smooth(y,.50,.77);
          wt[off+2]*=1-middle;wt[off+3]*=1-middle;idx[off]=0;wt[off]=middle;
        }
      }
    }
    // Partition triangles once, so the neutral fingers can be swapped
    // at the cuff without affecting the sleeve, watch or any other pose.
    if(geo.attributes.sleeve&&!watch){
      const left=[],right=[],base=[],ix=geo.index.array;
      const tip=k=>a.getY(k)<wy-.014&&geo.attributes.sleeve.getX(k)>235;
      for(let k=0;k<ix.length;k+=3){
        const i=ix[k],j=ix[k+1],l=ix[k+2];
        (tip(i)||tip(j)||tip(l)?(a.getX(i)>0?left:right):base).push(i,j,l);
      }
      if(left.length||right.length){
        ix.set(left);ix.set(base,left.length);ix.set(right,left.length+base.length);
        replaceHand.push([geo,left.length,right.length]);
      }
    }
    geo.setAttribute('skinIndex',new T.BufferAttribute(idx,4));
    geo.setAttribute('skinWeight',new T.BufferAttribute(wt,4));
    const bag=index===0&&/^(Waist pack|Front pocket)$/.test(o.parent.name);
    const shirt=/knit|flannel|hoodie/i.test(o.material.name);
    const cloth=shirt||bag||/cotton|denim/i.test(o.material.name);
    const material=strands?flowingTips(o.material,sway):cloth?garment(o.material,bag,shirt):o.material;
    // The top 2 cm of Zoe's trouser mesh is actually the folded green hem.
    // Dye by bind height so the join stays put when she bends or sits.
    if(index===1&&/Cotton chinos/i.test(material.name)){
      const dye=new T.BufferAttribute(new Float32Array(a.count*3),3);
      const hem=new T.Color(.028,.171,.048),color=new T.Color();
      for(let i=0;i<a.count;i++){
        const t=smooth(a.getY(i),.875,.882);
        color.copy(material.color).lerp(hem,t);
        dye.setXYZ(i,color.r,color.g,color.b);
      }
      material.vertexColors=true;material.color.setRGB(1,1,1);geo.setAttribute('color',dye);
    }
    const mesh=new T.SkinnedMesh(geo,material);mesh.bind(skeleton,new T.Matrix4());
    mesh.castShadow=true;mesh.frustumCulled=false;visual.add(mesh);
  });
  const canvas=document.createElement('canvas');canvas.width=128;canvas.height=128;
  const ctx=canvas.getContext('2d'),fade=ctx.createRadialGradient(64,64,4,64,64,64);
  fade.addColorStop(0,'#170f09aa');fade.addColorStop(1,'#170f0900');
  ctx.fillStyle=fade;ctx.fillRect(0,0,128,128);
  const shadow=new T.Mesh(new T.PlaneGeometry(.96,.59),new T.MeshBasicMaterial({map:new T.CanvasTexture(canvas),transparent:true,depthWrite:false}));
  shadow.rotation.x=-Math.PI/2;shadow.position.y=.008;visual.add(shadow);
  visual.name=cast[index].name;
  const vec=(x,y,z)=>new T.Vector3(x,y,z).normalize();
  // Bone targets are in chest coordinates. Use the actual local bind axes
  // of each model, then solve the wrist independently of the bent elbow.
  function pointAlong(joint,from,to,twist=0,parent=null){
    const absolute=new T.Quaternion().setFromUnitVectors(from.clone().normalize(),to);
    if(twist)absolute.premultiply(new T.Quaternion().setFromAxisAngle(to,twist));
    joint.quaternion.copy(absolute);
    if(parent)joint.quaternion.premultiply(parent.clone().invert());
    return absolute;
  }
  function thumbsUp({s,shoulder,elbow,wrist,thumb}){
    const upper=pointAlong(shoulder,elbow.position,vec(s*.31,-.59,.75),-s*.16);
    const lower=pointAlong(elbow,wrist.position,vec(-s*.43,.46,.81),s*.34,upper);
    thumb.quaternion.copy(lower).invert().multiply(new T.Quaternion().setFromEuler(new T.Euler(-.12,-s*.28,-s*.05)));
  }
  function onHip({s,shoulder,elbow,wrist}){
    const upper=pointAlong(shoulder,elbow.position,vec(s*(index===1?.70:.645),-.74,-.09),s*-.17);
    const lower=pointAlong(elbow,wrist.position,vec(-s*(index===1?.62:.69),-.58,.47),s*.18,upper);
    pointAlong(wrist,vec(-s*.05,-1,.05),vec(-s*.08,-1,-.10),-s*.25,lower);
  }
  function folded({s,shoulder,elbow,wrist}){
    // Raise one forearm above the other. The elbows reach forward to clear the chest.
    const top=s<0;
    const upper=pointAlong(shoulder,elbow.position,vec(s*.028,top?-.65:-.91,top?.84:.57),s*.6);
    const lower=pointAlong(elbow,wrist.position,vec(-s,top?-.005:.025,top?.17:.37),s*1.19,upper);
    pointAlong(wrist,vec(0,-1,0),vec(-s,.22,-.52),s*1.42,lower);
  }
  function peace({s,sign,shoulder,elbow,wrist}){
    const upper=pointAlong(shoulder,elbow.position,vec(s*.41,-.42,.82),-s*.42);
    const lower=pointAlong(elbow,wrist.position,vec(-s*.24,.94,.18),s*.45,upper);
    sign.quaternion.copy(lower).invert().multiply(new T.Quaternion().setFromEuler(new T.Euler(.14,-s*.07,s*.19)));
  }
  // Solve a reaching arm from the wrist goal. The elbow's pole points
  // down and slightly out, to keep the forearm clear of the chest.
  function reach(side,target,weight,hand=null,roll=.42){
    const {s,shoulder,elbow,wrist}=side;
    const base=shoulder.position.clone(),axis=target.clone().sub(base);
    const a=elbow.position.length(),b=wrist.position.length();
    const d=T.MathUtils.clamp(axis.length(),.09,a+b-.003);
    axis.normalize();
    const pole=vec(s*.46,-1,-.12);pole.addScaledVector(axis,-axis.dot(pole)).normalize();
    const x=(a*a+d*d-b*b)/(2*d);
    const upper=axis.clone().multiplyScalar(x).addScaledVector(pole,Math.sqrt(Math.max(0,a*a-x*x)));
    const lower=axis.multiplyScalar(d).sub(upper);
    const q=shoulder.quaternion.clone(),r=elbow.quaternion.clone();
    const top=pointAlong(shoulder,elbow.position,upper.normalize(),s*.17);
    pointAlong(elbow,wrist.position,lower.normalize(),s*.54,top);
    shoulder.quaternion.slerp(q,1-weight);elbow.quaternion.slerp(r,1-weight);
    if(hand){
      const original=wrist.quaternion.clone();
      pointAlong(wrist,vec(-s*.05,-1,.05),hand,s*roll,shoulder.quaternion.clone().multiply(elbow.quaternion));
      wrist.quaternion.slerp(original,1-weight);
    }
  }
  // Cache the three resting arm positions in the rider's frame so turning
  // the chair never changes the direction of the lean.
  const armRest=new Map();
  function restArm(side,seat,sit,lean){
    const {s,shoulder,elbow,wrist}=side;
    const chair=seat==='chair',ledge=seat==='ledge';
    const joints=[shoulder,elbow,wrist];
    function resting(direction){
      const key=seat+':'+s+':'+direction;
      if(!armRest.has(key)){
        const pitch=chair?.064+direction*.17:.095;
        const x=ledge?.228:chair?.156:.142;
        const y=ledge?-.002:chair?.078:.056;
        const z=ledge?.035:chair?.175+direction*.08:.165;
        const target=new T.Vector3(s*x,y,z+s*.006).multiplyScalar(size);
        target.applyAxisAngle(new T.Vector3(1,0,0),-pitch);
        const old=joints.map(b=>b.quaternion.clone());
        const palm=ledge?vec(s*.12,-.23,1):vec(-s*.45,chair?-.34:-.65,.85);
        reach(side,target,1,palm,1.13);
        armRest.set(key,joints.map((b,i)=>{
          const q=b.quaternion.clone();b.quaternion.copy(old[i]);return q;
        }));
      }
      return armRest.get(key);
    }
    const neutral=resting(0),moving=lean?resting(Math.sign(lean)):null;
    joints.forEach((b,i)=>{
      b.quaternion.slerp(neutral[i],sit);
      if(moving)b.quaternion.slerp(moving[i],Math.abs(lean)*sit);
    });
  }
  function actions(p){
    const sit=p.sit||0,sip=p.sip||0,grab=p.grab||0;
    if(sit){
      const chair=p.seat==='chair',ledge=p.seat==='ledge';
      const lean=chair?T.MathUtils.clamp((p.drive||0)/.93,-1,1):0;
      const pitch=chair?.064+lean*.17:.095;
      const h=ledge?.143:chair?.516:.671;
      // Let the shin hang under the knee. A high stool leaves the feet free.
      const drop=ledge?-.025:chair?.041:.079;
      const theta=Math.acos(drop/(.375*size))*sit;
      const shin=ledge||chair?(h+(ledge?.25:0)-drop-.115*size)/(.33*size):1;
      pelvis.position.y=T.MathUtils.lerp(.84*size,h+.02*size,sit);
      const upper=p.pose&&p.pose!==4&&!p.carry&&!grab&&!p.press;
      if(!upper){chest.rotation.set(pitch*sit,0,0);neck.rotation.x=-pitch*sit*.82}
      for(const side of sides){
        const {s,hip,knee,ankle}=side;
        const spread=chair?.32:ledge?.235:.34;
        hip.rotation.set(-theta,s*spread*sit,0,'YXZ');
        knee.rotation.set(theta,0,0);
        knee.scale.y=T.MathUtils.lerp(1,shin,sit);
        ankle.scale.y=1/knee.scale.y;
        ankle.rotation.set(0,-s*.09*sit,0);
        if(upper&&(p.pose===2||p.pose===3||side.thumb.visible||side.sign.visible))continue;
        restArm(side,p.seat,sit,lean);
      }
    }
    if(p.carry||grab){
      neck.rotation.x=-.35*sip;
      const held=new T.Vector3(-.23,sit?.22:.14,.31);
      held.lerp(new T.Vector3(-.069,.694,.147),sip).multiplyScalar(size);
      if(p.reachPoint&&grab){
        const low=1-T.MathUtils.smoothstep(p.reachPoint.y-visual.position.y,.14,.66);
        if(!sit&&low>0){
          const bend=low*grab,thigh=1.31*bend,shin=.58*bend;
          pelvis.position.y=size*(.84-.375*(1-Math.cos(thigh))-.33*(1-Math.cos(shin)));
          pelvis.position.z=size*(-.375*Math.sin(thigh)+.33*Math.sin(shin));
          for(const {hip,knee,ankle} of sides){
            hip.rotation.x=-thigh;knee.rotation.x=thigh+shin;ankle.rotation.x=-shin;
          }
          neck.rotation.x=-.33*bend;
        }
        chest.rotation.x+=(.52+.67*low)*grab;
        const point=chest.worldToLocal(p.reachPoint.clone());
        held.lerp(point,grab);
      }
      reach(sides[0],held,p.carry?1:grab,vec(.38,-1+.94*sip,.54));
    }
    const q=p.ride,b=q&&roadBikes.get(q.kind);
    if(b){
      const trike=q.kind==='cargo',mount=q.mount||0,grip=q.grip||0;
      const phase=(q.d||0)/.53,lean=q.lean||0;
      const h=trike?.835:q.kind==='giant'?.932:.957;
      const angle=(trike?.27:.75)*mount+(.32+.12*Math.abs(lean)*10)*grip*(1-mount);
      chest.rotation.set(angle+.84*(q.bend||0)-.85*(q.lift||0),0,lean*mount-(q.weight||0));
      pelvis.position.x+=q.weight||0;
      neck.rotation.x=-angle*.87+.10*grip;
      const swing=Math.sin(Math.PI*mount);
      const pedalY=.121*Math.sin(phase)+.107*Math.cos(phase);
      pelvis.position.y=T.MathUtils.lerp(pelvis.position.y,h+.067-.033*Math.pow(pedalY/.162,4),mount)+.09*swing;
      const footSpan=Math.max(Math.abs(q.first||0),Math.abs(q.second||0));
      const crouch=(q.bend||0)+.5*footSpan*footSpan/(.705*size)+.012*(q.lift||0);
      pelvis.position.y-=crouch;
      pelvis.position.z+=.019*mount;
      for(const side of sides){
        const {s,hip,knee,ankle,shoulder}=side;
        if(!mount&&(q.bend||q.lift||footSpan)){
          const first=s===q.side;
          const step=first?q.first:q.second;
          const down=.705*size-crouch-(first?q.toeA:q.toeB);
          const upper=.375*size,lower=.33*size;
          const kneeAngle=Math.acos(T.MathUtils.clamp((step*step+down*down-upper*upper-lower*lower)/(2*upper*lower),-1,1));
          const thigh=Math.atan2(step,down)+Math.atan2(lower*Math.sin(kneeAngle),upper+lower*Math.cos(kneeAngle));
          hip.rotation.set(-thigh,0,-q.weight/Math.max(.4,down));
          knee.rotation.x=kneeAngle;ankle.rotation.set(thigh-kneeAngle,0,-hip.rotation.z);
        }
        if(mount>0){
          // Match the crank, with the ball of each foot on the platform.
          const pedalX=-.071-s*(.121*Math.cos(phase)-.107*Math.sin(phase));
          const forward=pedalX+.232-.094;
          const far=s===q.side;
          const lift=(far?(trike?.36:.77):.075)*swing*swing;
          const down=pelvis.position.y-.02*size-(.285+s*pedalY+.092)-lift;
          const L=.375*size,S=.33*size,dist=Math.hypot(down,forward);
          const stretch=Math.max(1,dist/(L+S-.004));
          const flex=Math.acos(T.MathUtils.clamp((dist*dist/(stretch*stretch)-L*L-S*S)/(2*L*S),-1,1));
          const thigh=Math.atan2(forward,down)+Math.atan2(S*Math.sin(flex),L+S*Math.cos(flex));
          const weight=Math.min(1,mount*1.8);
          hip.rotation.set(-thigh*weight,0,s*(.036*weight+(far?.72:.16)*swing));
          knee.rotation.x=flex*weight;
          hip.scale.y=1+(stretch-1)*weight;
          ankle.scale.y=1/hip.scale.y;
          ankle.rotation.set((thigh-flex)*weight,0,0);
        }
        if(grip){
          const leftOfFrame=-s;
          const bar=new T.Vector3(trike?.214:.424,trike?1.098:.946,leftOfFrame*(trike?.285:.155));
          bar.sub(b.head.position).applyQuaternion(b.head.quaternion).add(b.head.position);
          const nearGrip=trike?new T.Vector3(.21,1.098,q.side*.284):new T.Vector3(.422,.95,q.side*.14);
          const saddle=new T.Vector3(-.244,h+.031,.025*q.side);
          const hand=(s===q.side?saddle:nearGrip).lerp(bar,T.MathUtils.smoothstep(mount,.05,.95));
          const target=chest.worldToLocal(b.bike.localToWorld(hand));
          const axis=target.clone().sub(shoulder.position).normalize();
          target.addScaledVector(axis,-.086);
          reach(side,target,grip,axis,1.12);
        }
      }
    }
    const cycle=roadBikes.get(p.bikeKind);
    if(cycle&&!p.bikeApproach){
      const t=p.bikeTime||0,grip=T.MathUtils.smoothstep(t,0,.44);
      const giant=p.bikeKind==='giant',bike=cycle.bike;
      const lean=1-T.MathUtils.smoothstep(t,.44,1.2);
      chest.rotation.x+=grip*(.31+.11*lean);
      neck.rotation.x+=grip*.18;
      // Right palm on the saddle, left palm around the near side of the bar.
      for(const side of sides){
        const hand=side.s<0?new T.Vector3(-.244,giant?.964:.989,-.024):
          new T.Vector3(.422,.951,-.139);
        const target=chest.worldToLocal(bike.localToWorld(hand));
        const axis=target.clone().sub(side.shoulder.position).normalize();
        target.addScaledVector(axis,-.085);
        reach(side,target,grip,axis,1.1);
      }
    }
    if(p.press>0&&p.panel){
      const target=chest.worldToLocal(p.panel.clone());
      const side=target.x<0&&!p.carry?sides[0]:sides[1];
      const axis=target.clone().sub(side.shoulder.position).normalize();
      target.addScaledVector(axis,-.133);
      reach(side,target,p.press,axis);
    }
  }
  // World landmark directions in body space. Keep the original limb lengths.
  function captured(j){
    const point=i=>new T.Vector3().fromArray(j,3*i).multiplyScalar(.001);
    const mid=(l,r)=>point(l).lerp(point(r),.5);
    const across=point(1).sub(point(2)).normalize();
    const up=mid(1,2).sub(mid(7,8)).normalize();
    const forward=new T.Vector3().crossVectors(across,up).normalize();
    if(forward.lengthSq()<.5)return;
    const basis=new T.Matrix4().makeBasis(new T.Vector3().crossVectors(up,forward).normalize(),up,forward);
    chest.quaternion.setFromRotationMatrix(basis);
    const face=point(0).sub(mid(13,14)).normalize().applyQuaternion(chest.quaternion.clone().invert());
    neck.rotation.set(T.MathUtils.clamp(-face.y-.1,-.45,.5),T.MathUtils.clamp(Math.atan2(face.x,face.z),-.85,.85),0,'YXZ');
    function aim(parent,child,i,k,inv){
      const dir=point(k).sub(point(i));
      if(dir.lengthSq()<.0001)return;
      dir.normalize().applyQuaternion(inv);
      parent.quaternion.setFromUnitVectors(child.position.clone().normalize(),dir);
    }
    let lowest=0;
    for(const side of sides){
      const {s,shoulder,elbow,hip,knee,wrist,ankle}=side;
      const d=s>0?0:1,local=chest.quaternion.clone().invert();
      aim(shoulder,elbow,1+d,3+d,local);
      aim(elbow,wrist,3+d,5+d,side.shoulder.quaternion.clone().invert().multiply(local));
      aim(hip,knee,7+d,9+d,new T.Quaternion());
      aim(knee,ankle,9+d,11+d,hip.quaternion.clone().invert());
      const lower=hip.quaternion.clone().multiply(knee.quaternion);
      ankle.quaternion.copy(lower).invert();
      lowest=Math.min(lowest,hip.position.y+knee.position.clone().applyQuaternion(hip.quaternion).y+ankle.position.clone().applyQuaternion(lower).y);
    }
    pelvis.position.y=T.MathUtils.clamp(.115*size-lowest,.26*size,.86*size);
  }
  function pose(n,stride=0,amount=0,actor=null){
    const rest=1-amount,duck=n===4?rest:0;
    const thigh=.74*duck,shin=.42*duck;
    const thumbs=n===1||n===8||n===9;
    const left=n===5||n===6||n===1||n===8,right=n===5||n===7||n===1||n===9;
    if(sides[1].sign.visible!==(!thumbs&&left)||sides[0].sign.visible!==(!thumbs&&right)||
       sides[1].thumb.visible!==(thumbs&&left)||sides[0].thumb.visible!==(thumbs&&right)){
      sides[1].sign.visible=!thumbs&&left;sides[0].sign.visible=!thumbs&&right;
      sides[1].thumb.visible=thumbs&&left;sides[0].thumb.visible=thumbs&&right;
      for(const [geo,l,r] of replaceHand){
        const start=left?l:0;
        geo.setDrawRange(start,geo.index.count-start-(right?r:0));
      }
    }
    // Half a cycle is a planted foot. Solve the knee from the ankle target
    // and keep the sole level while the other foot swings through.
    const cycle=stride%1,phase=(cycle*2)%1;
    const beat=cycle*2*Math.PI;
    const drop=amount*(.028+.012*Math.cos(2*beat));
    pelvis.position.y=size*(.84-.375*(1-Math.cos(thigh))-.33*(1-Math.cos(shin))-drop);
    pelvis.position.z=size*(-.375*Math.sin(thigh)+.33*Math.sin(shin));
    chest.rotation.set(.36*duck,n===3?-.09:n===8?.07:n===9?-.07:0,n===6?-.036:n===7?.036:0);
    neck.rotation.set(n===2?-.05:-.28*duck,n===3?.15:n===8?-.07:n===9?.07:0,n===6?.108:n===7?-.108:0);
    // The chest counter-rotates against the hips. Keep pose gestures intact.
    const sway=amount*Math.sin(beat);
    pelvis.position.x=.022*size*sway;
    pelvis.rotation.y=-.061*amount*Math.cos(beat);
    chest.rotation.y+=.117*amount*Math.cos(beat);
    chest.rotation.z-=.031*sway;
    neck.rotation.y-=.052*amount*Math.cos(beat);
    neck.rotation.z+=.022*sway;
    for(const side of sides){
      const {s,shoulder,elbow,hip,knee,wrist,ankle}=side;
      wrist.rotation.set(0,0,0);ankle.rotation.set(0,0,0);
      hip.scale.y=knee.scale.y=ankle.scale.y=1;
      hip.rotation.set(0,0,0,'XYZ');knee.rotation.set(0,0,0);
      const swing=(cycle>=.5)===(s>0);
      const z=amount*.23*(swing? -Math.cos(phase*Math.PI):1-2*phase);
      let lift=swing?amount*.077*Math.sin(phase*Math.PI)**2:0;
      if(actor&&treads.length&&!actor.sit){
        const ground=legSupport(actor,s,z,cycle,amount);
        const correction=(ground-visual.position.y)/size;
        lift+=correction;
        if(swing&&Math.abs(ankleFloor(actor,s,.23)-ankleFloor(actor,s,-.23))>.1)
          lift+=amount*.092*Math.sin(phase*Math.PI)**2;
      }
      const reach=.705-drop-lift;
      const bend=Math.acos(T.MathUtils.clamp((reach**2+z*z-.375**2-.33**2)/(2*.375*.33),-1,1));
      const forward=Math.atan2(z,reach)+Math.atan2(.33*Math.sin(bend),.375+.33*Math.cos(bend));
      hip.rotation.x=-forward;knee.rotation.x=bend;ankle.rotation.x=forward-bend;
      shoulder.rotation.set(z*1.24,0,s*.037*amount);
      elbow.rotation.set(-.22*amount+.32*z,0,0);
      if(side.thumb.visible)thumbsUp(side);
      if(n===2)onHip(side);
      if(n===3)folded(side);
      if(n===4){
        hip.rotation.x-=thigh;hip.rotation.z=s*.07*duck;
        knee.rotation.x+=thigh+shin;
        ankle.rotation.x-=shin;ankle.rotation.z=-s*.07*duck;
        shoulder.rotation.x-=.59*duck;shoulder.rotation.z=-s*.035*duck;
        elbow.rotation.x-=.21*duck;
      }
      if(side.sign.visible)peace(side);
    }
    if(actor?.joints&&!actor.sit&&!n)captured(actor.joints);
  }
  const wind=t=>{
    const step=visual.userData.stride*2*Math.PI;
    const walk=visual.userData.gait;
    sway.value.set(.0036*Math.sin(t*2.03)+.0013*Math.sin(t*3.3)+walk*.0045*Math.sin(step-.55),
      .0021*Math.cos(t*1.51)-walk*(.004+.003*Math.cos(2*step-.7)),t*2.45);
  };
  return {visual,pose,actions,wind,body:[[neck,.115,.126,.155,.145],[chest,.265,.19,.325,.135]],wrist:sides[0].wrist};
}
// Treads come from horizontal surfaces in the FM1 mesh. A foot samples its
// own support, separately from the damped walking camera.
const treads=[];
function findTreads(geometry){
  treads.length=0;
  for(const o of geometry.children){
    if(!/^(Threshold · granite tread|Stair tread|Step · tread)/i.test(o.name))continue;
    const box=new T.Box3().setFromObject(o);
    treads.push({minX:box.min.x,maxX:box.max.x,near:box.min.z,edge:box.max.z,h:box.max.y});
  }
  treads.sort((a,b)=>a.edge-b.edge);
}
function support(x,z){
  if(z<=.14&&Math.abs(x)<2.08)return 0;
  for(const step of treads)if(x>=step.minX&&x<=step.maxX&&z<=step.edge&&z>=step.near-.025)return step.h;
  return -.25;
}
function ankleFloor(p,s,along){
  const a=rad(p.r),dx=Math.sin(a),dz=Math.cos(a);
  const x=p.x+dx*along+s*.102*dz,z=-p.y+dz*along-s*.102*dx;
  return Math.max(support(x-.06*dx,z-.06*dz),support(x+.115*dx,z+.115*dz));
}
function legSupport(p,s,along,cycle,amount){
  const base=ankleFloor(p,s,along);
  if(!amount||((cycle>=.5)!==(s>0)))return base;
  const phase=(cycle*2)%1;
  // Swing starts and ends on different steps. Lift before the riser,
  // and delay the descent until the heel has cleared the edge.
  const start=ankleFloor(p,s,-.23-.46*phase);
  const end=ankleFloor(p,s,.23+.46*(1-phase));
  if(Math.abs(end-start)<.01)return base;
  const ease=end>start?T.MathUtils.smoothstep(phase,.01,.46):T.MathUtils.smoothstep(phase,.54,.99);
  return T.MathUtils.lerp(base,T.MathUtils.lerp(start,end,ease),amount);
}
function placeActor(p,stride=0,amount=0){
  if(p.ride&&roadBikes.has(p.ride.kind))showCycle(roadBikes.get(p.ride.kind),p.ride);
  const bike=roadBikes.get(p.bikeKind);
  if(bike)showBike(bike,p.bikeApproach?0:p.bikeTime);
  if(!p.rig)return;
  const v=p.rig.visual;
  // Use the lower planted foot as support when straddling a stair.
  const heights=[-1,1].map(s=>{
    const phase=(stride*2)%1,swing=(stride%1>=.5)===(s>0);
    const along=amount*.23*(swing?-Math.cos(phase*Math.PI):1-2*phase);
    return legSupport(p,s,along,stride%1,amount);
  });
  const ground=Math.min(...heights);
  v.position.set(p.x,ground,-p.y);v.rotation.y=rad(p.r);
  v.userData.stride=stride;v.userData.gait=amount;
  p.rig.pose(p.sit&&p.pose===4||p.carry||p.press||p.grab||p.bikeKind||p.ride?0:p.pose,stride,amount,p);
  p.rig.actions(p);
}

const catalog=Object.fromEntries(items.map(v=>[v.id,v]));
let festive=false,festiveLit=true,seasonTree=true;
const tree={id:'tree',name:'聖誕樹連禮物',x:-.49,y:.57,x0:-.49,y0:.57,w:.74,h:.74,r:0,wall:false,small:false,angle:0,enabled:false,lit:false,parts:[]};
catalog.tree=tree;
function enableTree(on){
  if(on&&!tree.enabled)items.push(tree);
  if(!on&&tree.enabled)items.splice(items.indexOf(tree),1);
  tree.enabled=on;
  if(!on)tree.lit=false;
}
const rad=d=>d*Math.PI/180;
const wrapAngle=a=>((a%360)+360)%360;
const angleDelta=(a,b)=>wrapAngle(b-a+180)-180;
const office=catalog.chair;
const chairYaw=c=>wrapAngle(c.r+office.angle-90);
const chairState=({x,y,r,roll=0})=>({x,y,r,roll});
let visibleChair=office,chairShadow;
const upAxis=new T.Vector3(0,1,0);
function showChair(c=office){
  visibleChair=c;
  const spinSeat=new T.Quaternion().setFromAxisAngle(upAxis,rad(c.r));
  if(chairShadow)chairShadow.position.set(c.x,.006,-c.y);
  for(const part of office.parts){
    const {obj,start,q}=part;
    obj.position.copy(start);
    if(part.base){
      obj.quaternion.copy(q);
      if(part.wheel)obj.rotateZ((c.roll||0)/.033);
    }else{
      obj.position.x-=office.x0;obj.position.z+=office.y0;
      obj.position.applyQuaternion(spinSeat);
      obj.position.x+=office.x0;obj.position.z-=office.y0;
      obj.quaternion.copy(spinSeat).multiply(q);
    }
    obj.position.x+=c.x-office.x0;obj.position.z-=c.y-office.y0;
  }
}
function spin(x,y,a) {
  const c=Math.cos(rad(a)),s=Math.sin(rad(a));
  return [x*c-y*s,x*s+y*c];
}
function local(p,x,y){return spin(x-p.x,y-p.y,-p.angle-p.r)}
function radius(p,angle=0){
  const a=rad(p.angle+p.r-angle);
  return (Math.abs(Math.cos(a))*p.w+Math.abs(Math.sin(a))*p.h)/2;
}
function intersects(a,b) {
  if((a.wall&&b.wall)||a.small!==b.small||a===b)return false;
  if(a.id==='chair'||b.id==='chair'||a.id==='stool'||b.id==='stool'){
    const circle=['chair','stool'].includes(a.id)?a:b, other=circle===a?b:a;
    return distanceTo(other,circle.x,circle.y)<circle.w*.5-.015;
  }
  return [a.angle+a.r,b.angle+b.r].every(t=>[t,t+90].every(axis=>
    Math.abs(spin(b.x-a.x,b.y-a.y,-axis)[0])<radius(a,axis)+radius(b,axis)-.016));
}
function distanceTo(p,x,y) {
  const [a,b]=local(p,x,y);
  if(['chair','stool','tree'].includes(p.id))return Math.hypot(a,b)-p.w/2;
  return Math.hypot(Math.max(Math.abs(a)-p.w/2,0),Math.max(Math.abs(b)-p.h/2,0));
}
// One additional four-module bay between the shop corner and lift.
function returnHall(x,z,pad=.20){
  return x>3.19+pad&&x<5.55-pad&&z> -5.78+pad&&z<1.62;
}
function canWalk(x,z,filming=false,push=false,ignoreBike=null){
  if(filming&&z>=2.53&&z<=7.5&&x>=-3.9&&x<=3.7)return true;
  const y=-z;
  if(!filming)for(const [k,b] of roadBikes){
    if(k!==ignoreBike&&inBike(b.display,x,z,.152))return false;
  }
  if(festive&&seasonTree&&!tree.enabled&&Math.hypot(x+1.61,z-.83)<.44)return false;
  if(!push&&Math.abs(x-gate.x)<1.06&&leaves.some(l=>leafClearance(l,x,z)<-.0001))return false;
  if(x < -7.70){
    if(x < -8.34)return x>-11.974 && Math.abs(y+1.74)<1.825;
    return Math.abs(z-gate.z)<.565;
  }
  if(returnHall(x,z))return true;
  if(x>4.51+liftSetback){
    if(x>5.24+liftSetback)return x<6.68+liftSetback && Math.abs(y+1.745)<.697;
    return doors.lift>.87 && Math.abs(y+1.745)<.314;
  }
  if(y < -2.68 || y>catalog.north.y-.16)return false;
  if(y>catalog.boardWall.y-.05&&x<catalog.angleWall.x+.176+Math.max(0,Math.min(.20,(4.866-y)*.392)))return false;
  if(y>0 && ['boardWall','angleWall'].some(k=>distanceTo(catalog[k],x,y)<.146))return false;
  if(x>3.77+liftSetback && (y>-.84||y< -2.54))return false;
  if(y>-.29 && (x<catalog.west.x+.185||x>catalog.east.x-.20))return false;
  if(y<.25&&y>-.29&&(x< -1.75||x>1.56))return false;
  return !items.some(p=>!p.actor&&!p.small&&(p===office?Math.hypot(x-visibleChair.x,y-visibleChair.y)-office.w/2:distanceTo(p,x,y))<.135);
}
function streetLevel(z,x=0){
  if(x>3.1)return -.25;
  if(!treads.length)return -.25*T.MathUtils.smoothstep(z,.165,.58);
  let level=0;
  for(let i=0;i<treads.length;i++){
    const t=treads[i],next=treads[i+1];
    const span=Math.min(.195,(t.edge-t.near)*.77);
    level=T.MathUtils.lerp(level,t.h,T.MathUtils.smoothstep(z,t.near,t.edge-span));
    level=T.MathUtils.lerp(level,next?next.h:-.25,T.MathUtils.smoothstep(z,t.edge-span,t.edge+span));
  }
  return level;
}
function relocate(p,x,y,r){
  const oldAngle=p.r;
  p.r=((Math.round(r)%360)+360)%360;
  const clamp=T.MathUtils.clamp;
  if(p.actor){p.x=clamp(x,-11.97,6.68+liftSetback);p.y=clamp(y,-3.56,7.3);return}
  if(p.wall){
    if(p.id==='north'){p.y=clamp(y,5.85,7.46);p.r=0}
    else if(p.id==='west'||p.id==='east'){p.x=clamp(x,p.x0-.52,p.x0+.52);p.r=0}
    else {p.x=clamp(x,-2.22,2.22);p.y=clamp(y,1,6.25)}
    return;
  }
  if(p.small){
    const base=catalog.counter;
    const [dx,dy]=local(base,x,y);
    const lx=base.w/2-radius(p,base.r),ly=base.h/2-radius(p,base.r+90);
    const [u,v]=spin(clamp(dx,-lx,lx),clamp(dy,-ly,ly),base.r);
    x=base.x+u;y=base.y+v;
  } else {
    const round=['chair','stool','tree'].includes(p.id);
    const rx=round?p.w*.5:radius(p),ry=round?p.h*.5:radius(p,90);
    x=clamp(x,catalog.west.x+.002+rx,catalog.east.x-.002-rx);
    if(y+ry>catalog.boardWall.y-.065&&x-rx<catalog.angleWall.x+.04){
      if(y>catalog.boardWall.y+.1)x=Math.max(x,catalog.angleWall.x+.044+rx);
      else y=catalog.boardWall.y-.066-ry;
    }
    y=clamp(y,p===tree?-2.3:-.37+ry,catalog.north.y-.01-ry);
    // Keep the stand on a level surface, clear of the entry steps.
    if(p===tree&&y>-.83&&y<.395)y=y<-.20?-.83:.395;
    if(p.id==='counter'){
      for(const ob of items.filter(q=>q.small)){
        const [dx,dy]=spin(ob.x-p.x,ob.y-p.y,p.r-oldAngle);
        ob.x=x+dx;ob.y=y+dy;ob.r=(ob.r+p.r-oldAngle+360)%360;
      }
    }
  }
  p.x=x;p.y=y;
}
function encodeLayout(){
  return items.filter(p=>p===tree||p.pose||Math.abs(p.x-p.x0)>.00049||Math.abs(p.y-p.y0)>.00049||p.r)
    .map(p=>[p.id,Math.round(p.x*1000),Math.round(p.y*1000),wrapAngle(Math.round(p.r)),...(p===tree?[+p.lit]:p.actor?[p.pose]:[])].join(',')).join(';');
}
function restoreLayout(str){
  if(typeof str!=='string'||str.length>1200)return false;
  const rows=str?str.split(';').map(row=>row.split(',')):[];
  if(rows.length>Object.keys(catalog).length||rows.some(v=>(catalog[v[0]]?.actor?(v.length!==5||!(/^[0-9]$/).test(v[4])):v[0]==='tree'?(v.length!==5||!['0','1'].includes(v[4])):v.length!==4)||!Object.hasOwn(catalog,v[0])||
    v.slice(1).some(n=>!/^[-]?[0-9]{1,5}$/.test(n))))return false;
  const savedTree=rows.find(r=>r[0]==='tree');
  enableTree(!!savedTree);tree.lit=savedTree?.[4]==='1';
  for(const p of items){p.x=p.x0;p.y=p.y0;p.r=0;if(p.actor)p.pose=Number(rows.find(v=>v[0]===p.id)?.[4]||0)}
  for(const [id,x,y,r] of rows.sort((a,b)=>(catalog[b[0]].wall-catalog[a[0]].wall)||(catalog[a[0]].small-catalog[b[0]].small)))
    relocate(catalog[id],x/1000,y/1000,+r);
  return true;
}
function movePoint(p,v){
  const [x,y]=spin(v.x-p.x0,-v.z-p.y0,p.r);
  return pos(p.x+x,p.y+y,v.y);
}
function layoutTransforms(geometry){
  const resize=[];
  for(const obj of geometry.children){
    if(obj.userData.layout){
      // Anchor all tray parts, including coins, to the new layout origin.
      // Saved placements then use the same absolute coordinates as before.
      if(obj.userData.layout==='cash'){
        obj.position.x+=catalog.cash.x0-(-1.828);
        obj.position.z-=catalog.cash.y0-.831;
      }
      if(obj.userData.layout==='boardWall'&&!/^(Staff partition|Isolator|Power board|Distribution|Switchboard|Basket|Hanging basket|Riser|Service rail|Breaker|Short pipe|Lower pipe|Black lead|Black plug|Grey lead|Conduit sleeve|Plug ·|Socket|Fixing|Looped string)/.test(obj.name))obj.position.x+=.118;
      continue;
    }
    const n=obj.name;
    const b=new T.Box3().setFromObject(obj),c=b.getCenter(new T.Vector3()),y=-c.z;
    let k;
    if(/^Staff partition/.test(n))k=y>4.49?'angleWall':'boardWall';
    else if(/^(Clock |Wall clock|Notice|Clear tape over notices|Rule ·|Wooden scale rule|Hanging bags|Suspended bag|Lighting flex|Menu wall freezer tube|Short white wire|Socket ·|Plug ·|Clear sleeve|Yellowed tape|Clouded tape|Redrawn product card)/.test(n)&&c.x<.115&&c.x>-1.94&&y>4&&y<4.48){
      k='boardWall';obj.position.x+=.114;
    }
    else if(/^(Rear masonry|Rear tiles|Blackened upper rear)/.test(n))k='north';
    else if(/^(FM1 floor slab|Patterned original stall floor|Spalled concrete ceiling)/.test(n)){
      resize.push({obj,v:obj.position.clone(),s:obj.scale.clone(),type:'floor'});continue;
    }
    else if(/^(Shop side structural wall|Glazed side wall tiles|Blackened upper side)/.test(n))k=c.x<0?'west':'east';
    else if(y>.055&&y<6.37&&Math.abs(c.x)>1.72&&!/^(Market |Adjacent |Ceiling |Shop side)/.test(n))k=c.x<0?'west':'east';
    else if(y>6.35&&Math.abs(c.x)<2.05)k='north';
    if(k)obj.userData.layout=k;
  }
  for(const obj of geometry.children){
    const p=catalog[obj.userData.layout];
    if(p)p.parts.push({obj,start:obj.position.clone(),q:obj.quaternion.clone()});
  }
  // Tip the cushion's raised lip down under the thighs, including its seam.
  const yaw=rad(chairYaw({r:0}));
  const tilt=new T.Quaternion().setFromAxisAngle(new T.Vector3(Math.cos(yaw),0,-Math.sin(yaw)),.15);
  const pivot=new T.Vector3(office.x0,.46,-office.y0);
  for(const part of office.parts){
    if(/seat pad|seat underside|sewn piping/i.test(part.obj.name)&&new T.Box3().setFromObject(part.obj).max.y<.6){
      part.start.sub(pivot).applyQuaternion(tilt).add(pivot);
      part.q.premultiply(tilt);
    }
    part.base=/swept base|fork|castor|stem sleeve|chrome lift/i.test(part.obj.name);
    part.wheel=/twin castor/i.test(part.obj.name);
    // Lower the adjustable seat as a unit. Keep the wheels on the floor.
    if(!part.base||/chrome lift/i.test(part.obj.name))part.start.y-=.103;
    if(/stem sleeve/i.test(part.obj.name))part.start.y-=.031;
  }
  const shade=document.createElement('canvas');shade.width=shade.height=64;
  const brush=shade.getContext('2d'),g=brush.createRadialGradient(32,32,1,32,32,32);
  g.addColorStop(0,'#25170899');g.addColorStop(.58,'#25170864');g.addColorStop(1,'#25170800');
  brush.fillStyle=g;brush.fillRect(0,0,64,64);
  chairShadow=new T.Mesh(new T.PlaneGeometry(.91,.91),new T.MeshBasicMaterial({transparent:true,depthWrite:false,map:new T.CanvasTexture(shade)}));
  chairShadow.rotation.x=-Math.PI/2;geometry.add(chairShadow);
  const canvas=document.createElement('canvas');
  canvas.width=672;canvas.height=1104;
  const ctx=canvas.getContext('2d');
  const texture=new T.CanvasTexture(canvas);
  const shadow=new T.Mesh(new T.PlaneGeometry(4.2,6.9),new T.MeshBasicMaterial({
    map:texture,transparent:true,depthWrite:false,opacity:.88
  }));
  shadow.rotation.x=-Math.PI/2;
  shadow.position.copy(pos(0,3.075,.003));
  geometry.add(shadow);
  return (redraw=true)=>{
    for(const p of items){
      if(p===office){showChair();continue}
      if(p.actor){placeActor(p);continue}
      const rotation=new T.Quaternion().setFromAxisAngle(new T.Vector3(0,1,0),rad(p.r));
      for(const {obj,start,q} of p.parts){
        obj.position.copy(movePoint(p,start));
        obj.quaternion.copy(rotation).multiply(q);
      }
    }
    const {west,east,north}=catalog,dx=(east.x+west.x)/2,sx=(east.x-west.x)/4.1,sy=north.y/6.49;
    for(const {obj,v,s} of resize){
      obj.scale.set(s.x*sx,s.y,s.z*sy);obj.position.set(dx+v.x*sx,v.y,v.z*sy);
    }
    for(const p of [west,east,north])for(const {obj,start} of p.parts){
      if(/^(Rear masonry|Rear tiles|Blackened upper rear)/.test(obj.name)){
        obj.scale.x= (obj.userData.origX??=obj.scale.x)*sx;obj.position.x=dx+start.x*sx;
      } else if(/^(Shop side structural wall|Glazed side wall tiles|Blackened upper side)/.test(obj.name)){
        obj.scale.z=(obj.userData.origZ??=obj.scale.z)*sy;obj.position.z=start.z*sy;
      }
    }
    shadow.visible=redraw;
    if(!redraw)return;
    ctx.setTransform(160,0,0,160,336,1044);
    ctx.clearRect(-2.1,-6.525,4.2,6.9);
    ctx.fillStyle='rgba(28,19,12,.58)';ctx.filter='blur(10px)';
    for(const p of items.filter(p=>p!==office&&!p.actor&&!p.small&&!p.wall)){
      ctx.save();ctx.translate(p.x,-p.y);ctx.rotate(-rad(p.r+p.angle));
      ctx.fillRect(-p.w/2,-p.h/2,p.w,p.h);ctx.restore();
    }
    texture.needsUpdate=true;
  };
}
function overheadCutaway(geometry) {
  const hide = /^(Market |Adjacent market|Spalled concrete|Storefront transom|Original storefront|Old sandwich|Roller shutter|Corner tile jamb|Aluminium door|Folding door|Stacked folding door|White folding door|Raised guiding|Tactile paving|Worn corridor|Service door|Recessed passage|Stall passage|Wall mounted corridor|Short rail wall|Ceiling |Main shop tube|Deep work area tube|Corridor fluorescent|Exposed front ceiling|High level steel|Fluorescent end hanger|Blackened upper|High extraction|Vent louver|Right preparation tube|Banner strip)|hanging lead|wire clip|cord binding/;
  const bounds = new T.Box3();
  return geometry.children.filter(obj => {
    if (/^Staff partition/.test(obj.name)||hide.test(obj.name)) return true;
    bounds.setFromObject(obj);
    return bounds.min.x>1.92 || (bounds.min.y>2.38 && !/fan/i.test(obj.name));
  });
}

async function main() {
  const renderer = new T.WebGLRenderer({antialias: !mobile, powerPreference:'high-performance'});
  const ctx=renderer.getContext?.(),debug=ctx?.getExtension('WEBGL_debug_renderer_info');
  const cpu=debug&&/swiftshader|llvmpipe/i.test(ctx.getParameter(debug.UNMASKED_RENDERER_WEBGL));
  renderer.setPixelRatio(Math.min(devicePixelRatio, mobile ? 1.25 : 1.8));
  renderer.toneMapping = T.ACESFilmicToneMapping;
  renderer.toneMappingExposure = .70;
  host.prepend(renderer.domElement);
  renderer.domElement.setAttribute('aria-label', '可探索的坪洲街市三維場景');

  const scene = new T.Scene();
  scene.background = new T.Color('#151715');
  scene.add(new T.HemisphereLight('#e2ecfb','#b1a592', .94));
  const area = new T.Scene();
  area.background = new T.Color(.15,.16,.17);
  for (const [p, s, gain] of [[pos(0,1.4,3),[2.1,.11,.17],4],[pos(0,-1,2.8),[2.4,.2,.5],2.5]]) {
    const b = new T.Mesh(new T.BoxGeometry(...s), new T.MeshBasicMaterial({color: new T.Color(gain,gain,gain)}));
    b.position.copy(p);
    area.add(b);
  }
  const pmrem = new T.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(area, .13).texture;
  pmrem.dispose();
  const points = [
    [3.23,-1.49,2.45,'#fff1cf',23], [-5.99,-1.43,2.81,'#eaf1ff',23],
    [0,1.24,2.77,'#dceaff',23], [1.84,2.70,2.35,'#dbe9ff',14],
    [5.94,-1.74,1.71,'#ffffea',6],[-10.05,-1.74,2.43,'#fff6eb',19],[-1.11,4.05,1.78,'#c1dfff',1.2], [.02,5.20,2.48,'#e1edff',12], [-1.833,3.135,2.257,'#d1e6ff',2.3],
    [-.78,1.90,1.48,'#ff9956',8], [1.525,1.26,1.58,'#ff9956',6],
    [-1.52,.59,1.68,'#ffe2a8',3.2], [0,-1.38,2.94,'#eaf1ff',30],
  ];
  for (const [x,y,z,c,power] of points) {
    const l = new T.PointLight(c,power*.62,7,2);
    l.position.copy(pos(x,y,z));
    scene.add(l);
  }
  let sceneData;
  try{
    sceneData=await loadModel();
    if(new DataView(sceneData.buffer).getUint32(0,true)!==0x46546c67)throw Error('Invalid scene data');
  }catch(error){
    if(location.protocol==='file:')throw error;
    const backup=await fetchAsset('shop44-raw.bin');
    if(!backup.ok)throw error;
    sceneData=new Uint8Array(await backup.arrayBuffer());
  }
  const geometry=await model(sceneData);
  // Retain the original cab, call controls, door leaves and materials as a unit.
  for(const o of geometry.children){
    const n=o.name;
    if(/^Market lift · |^Market facade (pillar|return)/.test(n)||
       /^(Forked tile|Fractured glaze|Grime at edge|Tile glaze)/.test(n)&&o.position.x>4.8)
      o.position.x+=liftSetback;
    if(/^(Adjacent market bay|Adjacent market · base|Market facade tiles)/.test(n)
        &&new T.Box3().setFromObject(o).min.x>1.9){
      o.position.x=2.12+(o.position.x-2.12)*.5;
      o.scale.x*=.5;
    }
  }
  const hall=new T.Group();hall.name='Market return hall';geometry.add(hall);
  const finish=(color,roughness=.65)=>new T.MeshStandardMaterial({color,roughness});
  function ceramic(color,w,h,rough){
    const tile=document.createElement('canvas');tile.width=tile.height=128;
    const c=tile.getContext('2d');c.fillStyle=color;c.fillRect(0,0,128,128);
    c.strokeStyle='#847b6b';c.lineWidth=2;c.strokeRect(0,0,128,128);
    c.strokeStyle='#fff7dc';c.lineWidth=1;c.strokeRect(2,2,124,124);
    for(let j=0;j<1900;j++){c.fillStyle=j%2?'#36220a12':'#fffaea19';c.fillRect(j*67%127,j*j*17%127,2,2)}
    const map=new T.CanvasTexture(tile);map.colorSpace=T.SRGBColorSpace;
    map.wrapS=map.wrapT=T.RepeatWrapping;map.repeat.set(w,h);
    const m=finish(0xffffff,rough);m.map=map;return m
  }
  const wall=ceramic('#d3cbb2',1,16,.44),floor=ceramic('#aa9376',8,20,.52);
  const trim=finish(0x82796a),paint=finish(0xd9d4c8),yellow=finish(0xe5b731);
  const unit=new T.BoxGeometry();
  function block(x,y,z,w,h,d,m){
    const b=new T.Mesh(unit,m);b.scale.set(w,h,d);b.position.set(x,y,z);
    b.castShadow=b.receiveShadow=true;hall.add(b);return b
  }
  wall.map.repeat.set(24,15);
  for(const x of [3.09,5.65]){
    block(x,1.58,-2.93,5.92,3.66,.20,wall).rotation.y=Math.PI/2;
    block(x,-.12,-2.93,.23,.26,5.92,trim);
    block(x,2.89,-2.93,.247,.056,5.92,trim)
  }
  // Continue the shop's scanned tile finish along both legs of the turn.
  const paving=geometry.getObjectByName('Market passage quarry tiles')?.children[0]?.material;
  function pave(x,z,w,d,across){
    if(!paving?.map)return;
    const mat=paving.clone();mat.map=paving.map.clone();
    mat.map.wrapS=mat.map.wrapT=T.RepeatWrapping;
    mat.map.repeat.set(w/8.2,d/2.91);mat.map.needsUpdate=true;
    const tile=new T.Mesh(new T.PlaneGeometry(w,d),mat);
    tile.rotation.set(-Math.PI/2,across?Math.PI/2:0,0,'YXZ');
    tile.position.set(x,-.248,z);tile.receiveShadow=true;hall.add(tile)
  }
  block(4.37,-.333,-2.89,2.43,.166,5.85,floor);
  pave(4.37,-2.886,5.838,2.40,true);
  pave(4.804,1.48,liftSetback,2.91,false);
  block(3.187,1.565,.024,.07,3.65,.126,trim);
  for(let i=0;i<18;i++){
    const z=1.419-i*.352;
    block(4.224,-.237,z,.331,.018,.346,yellow);
    for(let j=-2;j<=2;j++)block(4.224+j*.062,-.225,z,.029,.012,.295,yellow)
  }
  block(4.37,3.466,-2.92,2.6,.12,5.9,paint);
  block(4.37,1.58,-5.87,2.45,3.66,.18,trim);
  for(let i=0;i<32;i++)block(4.37,-.16+.092*i,-5.75,2.31,.087,.063,trim);
  block(4.804,-.336,1.47,liftSetback,.172,2.91,ceramic('#ae987b',5,10,.52));
  block(4.804,3.466,1.54,liftSetback,.12,3.17,paint);
  block(4.8,1.58,3.01,liftSetback,3.66,.16,paint);
  for(let i=0;i<4;i++){
    block(4.224+i*.352,-.237,1.8,.346,.018,.331,yellow);
    for(let j=-2;j<=2;j++)block(4.224+i*.352,-.225,1.8+j*.062,.295,.012,.029,yellow)
  }
  const tube=new T.MeshBasicMaterial({color:0xfffee6});
  for(const z of [-1.26,-4.22]){
    block(4.37,3.34,z,1.41,.14,.19,trim);block(4.37,3.26,z,1.34,.05,.122,tube)
  }
  sceneData=null;
  scene.add(geometry);findTreads(geometry);
  // Roll about the line through the tyre contact patches. The GIANT's
  // lower drop meets the rail first, the higher bar ends meet plaster.
  function registerRoadBike(kind,bike,batches,parts){
    const rim=.0135,ground=bike.position.y;
    const height=a=>ground+rim*(1-Math.cos(a));
    const points=[];
    for(const {p} of batches.values()){
      for(let i=0;i<p.length;i+=3)if(p[i+2]>.12&&p[i+1]>.68)points.push([p[i+1],p[i+2]]);
    }
    function touches(a){
      const c=Math.cos(a),s=Math.sin(a),base=height(a);
      return points.some(([y,z])=>{
        const depth=bike.position.z+y*s+z*c;
        return depth>=2.926||Math.hypot(base+y*c-z*s-.53,depth-2.858)<=.024;
      });
    }
    let lo=0,hi=.22;
    for(let i=0;i<15;i++){
      const mid=(lo+hi)/2;
      if(touches(mid))hi=mid;else lo=mid;
    }
    if(kind==='cargo')lo=0;
    const home={kind,x:bike.position.x,z:bike.position.z,a:kind==='cargo'?Math.PI:0,d:0,lean:lo,steer:0};
    const state={bike,angle:lo,height,home,base:home,...parts};
    showCycle(state,home);
    roadBikes.set(kind,state);
  }
  function letGo(v){
    const b=roadBikes.get(v?.bikeKind);
    if(b)showBike(b);
    delete v.bikeKind;delete v.bikeTime;delete v.bikeRelease;delete v.bikeApproach;
  }
  const easeRide=(t,l=0,h=1)=>T.MathUtils.smoothstep(t,l,h);
  const rideFacing=q=>90+T.MathUtils.radToDeg(q.a);
  const rideSide=q=>rideFacing(q)+90*q.side;
  // Keep the front tyre narrow and test the full width of the bar and rear axle.
  // Each interval is [rear, front, half width] in metres, measured along the bike.
  const cycleBounds={
    cargo:[[-1.13,-.27,.399],[-.27,.14,.16],[.14,.36,.353],[.36,.91,.065]],
    road:[[-.845,.286,.145],[.286,.615,.225],[.615,.847,.057]]
  };
  function cycleBoxes(q){
    const c=Math.cos(q.a),s=Math.sin(q.a);
    return (q.kind==='cargo'?cycleBounds.cargo:cycleBounds.road).map(([l,r,w])=>{
      const u=(l+r)*.5,h=(r-l)*.5;
      return {x:q.x+c*u,z:q.z-s*u,c,s,h,w,rx:Math.abs(c)*h+Math.abs(s)*w,rz:Math.abs(s)*h+Math.abs(c)*w};
    });
  }
  function boxGap(a,b){
    const x=b.x-a.x,z=b.z-a.z,cos=Math.abs(a.c*b.c+a.s*b.s),sin=Math.abs(a.c*b.s-a.s*b.c);
    return Math.max(
      Math.abs(x*a.c-z*a.s)-a.h-b.h*cos-b.w*sin,
      Math.abs(x*a.s+z*a.c)-a.w-b.w*cos-b.h*sin,
      Math.abs(x*b.c-z*b.s)-b.h-a.h*cos-a.w*sin,
      Math.abs(x*b.s+z*b.c)-b.w-a.w*cos-a.h*sin);
  }
  function cycleContacts(q,rider){
    const boxes=cycleBoxes(q),contacts=new Map();
    function add(key,depth){
      if(depth>1e-7)contacts.set(key,Math.max(depth,contacts.get(key)||0));
    }
    function disc(key,x,z,r){
      for(const a of boxes){
        const dx=x-a.x,dz=z-a.z;
        const u=Math.abs(dx*a.c-dz*a.s)-a.h,v=Math.abs(dx*a.s+dz*a.c)-a.w;
        add(key,r-Math.hypot(Math.max(u,0),Math.max(v,0))-Math.min(0,Math.max(u,v)));
      }
    }
    for(const a of boxes){
      add('west',-7.98-a.x+a.rx);add('east',a.x+a.rx-4.36-liftSetback);
      add('shop',.38-a.z+a.rz);add('rail',a.z+a.rz-2.836);
      if(a.x+a.rx>3.76+liftSetback)add('lift',Math.max(.82-a.z+a.rz,a.z+a.rz-2.61));
    }
    for(const {display:b} of roadBikes.values()){
      if(b.kind===q.kind||Math.abs(q.x-b.x)>2.5||Math.abs(q.z-b.z)>2.5)continue;
      for(const ob of cycleBoxes(b))for(const a of boxes)add(b.kind,.026-boxGap(a,ob));
    }
    for(const p of cast){
      if(p===rider||!p.rig?.visual.visible)continue;
      const pt=p.rig.visual.position;
      disc(p.id,pt.x,pt.z,.215);
    }
    if(festive&&seasonTree&&!tree.enabled)disc('tree',-1.61,.83,.34);
    return contacts;
  }
  function clearCycle(q,rider){return !cycleContacts(q,rider).size}
  function steerClear(q,ds,da,rider){
    // Try the requested arc, then straight or pivoting motion. A resting contact
    // never locks out a move which reduces an existing overlap in an old take.
    let previous;
    function accept(next){
      const hits=cycleContacts(next,rider);
      if(!hits.size)return true;
      previous??=cycleContacts(q,rider);
      if(!previous.size)return false;
      let better=hits.size<previous.size;
      for(const [id,depth] of hits){
        const old=previous.get(id)||0;
        if(depth>old+1e-7)return false;
        if(depth<old-1e-7)better=true;
      }
      return better;
    }
    function tryMove(d,turn,slide=0){
      const mid=q.a+turn*.5;
      const test={...q,a:q.a+turn,x:q.x+d*Math.cos(mid),z:q.z-d*Math.sin(mid)};
      if(slide){
        // Turn about a tyre touching the kerb, without moving down the lane.
        const hull=cycleBoxes(test);
        const high=Math.max(...hull.map(b=>b.z+b.rz)),low=Math.min(...hull.map(b=>b.z-b.rz));
        const dz=Math.max(0,.38-low)-Math.max(0,high-2.836);
        if(Math.abs(dz)>1.25*Math.abs(turn)+1e-6)return false;
        test.z+=dz;
      }
      if(!accept(test))return false;
      q.x=test.x;q.z=test.z;q.a=test.a;q.d+=d;
      if(!d)q.speed=0;
      return true;
    }
    if(tryMove(ds,da))return;
    if(da&&tryMove(ds,da,true))return;
    if(da&&ds&&tryMove(ds,0))return;
    if(da&&tryMove(0,da,true))return;
    // At a nose-to-nose contact the far end can still swing round the contact.
    if(da){
      const corners=cycleBounds[q.kind==='cargo'?'cargo':'road'];
      let best=null,dist=Infinity;
      for(const [rear,front,w] of corners)for(const u of [rear,front])for(const v of [-w,w]){
        const [x,z]=ridePos(q,u,v),next={...q,a:q.a+da};
        const [nx,nz]=ridePos(next,u,v);
        next.x+=x-nx;next.z+=z-nz;
        const move=Math.hypot(x-nx,z-nz);
        if(move<dist&&accept(next)){best=next;dist=move}
      }
      if(best){q.x=best.x;q.z=best.z;q.a=best.a}
    }
    q.speed=0;
  }

  function standBeside(q,side){
    return ridePos(q,.027,(q.kind==='cargo'?.515:.426)*side);
  }
  function exitSide(q,preferred){
    for(const side of [preferred,-preferred]){
      const [x,z]=standBeside(q,side);
      if(z>.39&&z<2.63&&x> -7.85&&x<4.27+liftSetback&&canWalk(x,z,false,false,q.kind))return side;
    }
    return 0;
  }
  function pickup(q,side,rider){
    if(q.kind==='cargo')return q;
    // One step towards the rider, in bike coordinates even when facing west.
    // Stop short of other vehicles and leave space for both feet throughout.
    let target=null;
    for(let i=1;i<=12;i++){
      const [x,z]=ridePos(q,0,side*i*.58/12),test={...q,x,z,lean:0};
      if(!clearCycle(test,rider)||exitSide(test,side)!==side)break;
      if(i>=3)target=test;
    }
    return target;
  }
  function destination(q,rider){
    const b=roadBikes.get(q.kind),dir=Math.cos(q.a)>=0?1:-1;
    // Getting straight back off reverses the pickup, even on a kickstand.
    if(q.pickupSpot){
      const [x,z,a,lean,tx,tz]=q.pickupSpot;
      if(Math.hypot(tx-q.x,tz-q.z)<.002&&Math.abs(a-q.a)<.002){
        const old={...q,x,z,a,lean};
        if(exitSide(old,q.side)===q.side&&Array.from({length:12},(_,i)=>sampleRide(q,old,(i+1)/12))
          .every(p=>clearCycle(p,rider)&&exitSide(p,q.side)===q.side))return old;
      }
    }
    // Keep the service recess and door clear. Only lean against solid rail spans.
    if(q.kind!=='cargo'&&q.z>=1.55&&Math.abs(Math.cos(q.a))>.67&&
       (q.x< -1.01||q.x>2.62)){
      const a=q.a+Math.atan2(-dir*Math.sin(q.a),dir*Math.cos(q.a));
      const parked={...q,a,z:b.home.z,lean:dir*b.angle,side:-dir};
      if(clearCycle(parked,rider)&&exitSide(parked,-dir)===-dir){
        let fits=true;
        for(let i=1;i<9;i++){
          const p=sampleRide(q,parked,i/9);
          if(!clearCycle(p,rider)||exitSide(p,-dir)!==-dir)fits=false;
        }
        if(fits)return parked;
      }
    }
    const side=exitSide(q,-dir);
    return side?{...q,side,lean:0}:null;
  }
  function handleBike(v,id){
    const rider=studioOn?actorTake()?.p:player;
    if(v.bikeKind){letGo(v);dirty=true;return}
    if(v.ride ? id!=='park-'+v.ride.kind : !id?.startsWith('lift-'))return;
    if(v.ride){
      const q=v.ride;
      if(q.mode!=='ride')return;
      const dest=destination(q,rider);
      if(!dest){notifyShot('兩邊都唔夠位落車，移開少少再試');return}
      v.ride={...q,mode:'off',clock:0,side:dest.side,speed:0,
        path:[q.x,q.z,q.a,q.lean,dest.x,dest.z,dest.a,dest.lean]};
    }else{
      const b=roadBikes.get(id.slice(5));if(!b)return;
      const parked=b.display;if(parked.mode)return;
      const preferred=bikeCoords(parked,v.x,-v.y)[1]>=0?1:-1;
      const side=exitSide(parked,preferred);
      if(!side){notifyShot('行去單車另一邊再試');return}
      const [sx,sz]=standBeside(parked,side);
      const target=pickup(parked,side,rider);
      if(!target){notifyShot('呢邊唔夠位拉車，請移開障礙物或行去另一邊');return}
      const q={...parked,mode:'on',side,clock:0,grip:0,mount:0,speed:0,steer:0};
      const turn=angleDelta(v.r,rideSide(q));
      q.approach=[v.x,-v.y,v.r,turn,Math.max(.25,Math.hypot(v.x-sx,v.y+sz)*1.23,Math.abs(turn)/300)];
      q.path=[q.x,q.z,q.a,q.lean,target.x,target.z,target.a,0];
      if(parked.kind!=='cargo')q.pickupSpot=[q.x,q.z,q.a,q.lean,target.x,target.z];
      v.ride=q;
    }
    v.gait=0;v.speed=0;delete v.joints;keys.clear();releaseStick();dirty=true;
  }
  function pedal(q,dt,rider){
    const trike=q.kind==='cargo';
    let drive=T.MathUtils.clamp(+keys.has('w')-keys.has('s')-steering.y,-1,1);
    if(Math.abs(drive)<.12)drive=0;
    // Braking down to zero must not turn into reverse while S is held.
    if(drive>=0)q.braking=false;
    if(trike&&drive<0&&(q.speed>0||q.braking)){q.braking=true;drive=0}
    const turn=T.MathUtils.clamp(+keys.has('a')-keys.has('d')-steering.x,-1,1);
    const max=trike?1.47:2.12;
    const target=drive*(drive<0?.92:slowWalk?.77:max*(keys.has('shift')?1.36:1));
    const n=Math.ceil(dt/.018)||1,h=dt/n;
    for(let i=0;i<n;i++){
      const accel=(q.braking||q.speed*drive<0?5:!drive?3.1:trike?1.45:2.25)*h;
      q.speed+=T.MathUtils.clamp(target-q.speed,-accel,accel);
      q.steer=T.MathUtils.damp(q.steer,turn*.63,10,h);
      const ds=q.speed*h;
      const da=Math.tan(q.steer)*ds/(trike?1.404:1.005)+turn*h*.91*(1-easeRide(Math.abs(q.speed),0,.75));
      if(!ds&&!da)continue;
      steerClear(q,ds,da,rider);
    }
    q.lean=trike?0:T.MathUtils.damp(q.lean,-q.steer*Math.abs(q.speed)*.062,8,dt);
  }
  // The same timeline runs backwards on return. The leading boot plants
  // before the frame crosses the gap, then the other boot comes alongside.
  function carryMotion(t,travel){
    const grip=easeRide(t,0,.33);
    const lift=easeRide(t,.46,.75)*(1-easeRide(t,1.53,1.82));
    const lead=easeRide(t,.69,1.15),trail=easeRide(t,1.12,1.60);
    const body=.5*(lead+trail),bike=easeRide(t,.814,1.584);
    const bend=.084*easeRide(t,.12,.46)*(1-easeRide(t,.46,.76))+
      .064*easeRide(t,1.51,1.81)*(1-easeRide(t,1.82,2.04));
    return {grip,lift:.103*lift,bend,body,bike,
      first:(body-lead)*travel,second:(body-trail)*travel,
      toeA:.081*Math.sin(lead*Math.PI),toeB:.072*Math.sin(trail*Math.PI),
      weight:.032*(Math.sin(Math.PI*lead)-Math.sin(Math.PI*trail))};
  }
  function transferCycle(v,q,local){
    const on=q.mode==='on',trike=q.kind==='cargo';
    const [x,z,a,lean,dx,dz,da,dl]=q.path;
    const travel=Math.hypot(dx-x,dz-z);
    const carry=!trike&&travel>.045;
    const start=carry?2.055:trike?.25:.38,end=start+.77;
    const t=on?local:end-local;
    const m=carry?carryMotion(t,travel):null;
    const u=m?m.bike:trike?0:easeRide(t,0,start);
    const progress=on?u:1-u;
    q.x=T.MathUtils.lerp(x,dx,progress);q.z=T.MathUtils.lerp(z,dz,progress);
    q.a=T.MathUtils.lerp(a,da,progress);
    q.mount=easeRide(t,start,end);
    q.grip=m?m.grip:easeRide(t,0,start);
    q.lean=trike?0:(on?lean:dl)*(1-easeRide(t,.28,carry?.52:start))+
      (on?0:lean)*easeRide(t,start,end);
    q.lift=m?.lift||0;q.bend=m?.bend||0;q.weight=m?.weight||0;
    q.first=m?.first||0;q.second=m?.second||0;q.toeA=m?.toeA||0;q.toeB=m?.toeB||0;
    // The rider's centre moves with the stance, not with the bicycle.
    const body=m?(on?m.body:1-m.body):progress;
    const standing={...q,x:T.MathUtils.lerp(x,dx,body),z:T.MathUtils.lerp(z,dz,body),
      a:T.MathUtils.lerp(a,da,body)};
    const [sx,sz]=standBeside(standing,q.side);
    const [rx,rz]=ridePos(q,-.232);
    v.x=T.MathUtils.lerp(sx,rx,q.mount);v.y=-T.MathUtils.lerp(sz,rz,q.mount);
    v.r=T.MathUtils.lerp(rideSide(standing),rideFacing(q),q.mount);
  }

  function advanceBike(v,dt){
    if(!v.ride){letGo(v);return}
    // Never mutate a recorded sample. Event paths are shallow copies.
    if(v.ride.mode==='ride'&&!v.ride.braking&&!v.ride.speed&&Math.abs(v.ride.steer)<.0001&&Math.abs(v.ride.lean)<.0001&&
       !steering.lengthSq()&&!['w','a','s','d'].some(k=>keys.has(k)))return;
    const q=v.ride={...v.ride},take=studioOn?actorTake():null;
    const view=take?.view||camera,rider=take?.p||player;
    const before=q.a;
    const moving=q.mode==='ride';
    v.gait=0;
    if(moving){
      pedal(q,dt,rider);
      view.rotation.y+=q.a-before;
      const [rx,rz]=ridePos(q,-.232);
      v.x=rx;v.y=-rz;v.r=rideFacing(q);
    }else{
      const on=q.mode==='on',t=q.clock+=dt;
      const start=on?q.approach[4]:0;
      if(on&&t<start){
        const [sx,sz,r,turn]=q.approach,[ex,ez]=standBeside(q,q.side);
        const u=easeRide(t,0,start);
        v.x=T.MathUtils.lerp(sx,ex,u);v.y=-T.MathUtils.lerp(sz,ez,u);v.r=r+turn*u;
        v.gait=.65*Math.sin(Math.PI*t/start);v.stride=(v.stride||0)+dt*v.gait*1.55;dirty=true;return;
      }
      transferCycle(v,q,t-start);
      q.steer=T.MathUtils.damp(q.steer,0,16,dt);
      if(on&&q.mount>0){
        const yaw=q.a-Math.PI/2;
        view.rotation.y+=Math.atan2(Math.sin(yaw-view.rotation.y),Math.cos(yaw-view.rotation.y))*(1-Math.exp(-7*dt));
        view.rotation.x=T.MathUtils.damp(view.rotation.x,-.18,6,dt);
      }
      if(on&&q.mount===1){
        q.mode='ride';delete q.path;delete q.clock;delete q.approach;
        notifyShot(mobile?'搖桿踩車轉向 · 撳落車泊車':q.kind==='cargo'?'W 前進 · S 煞停，再撳先後退 · A / D 轉向 · E 落車':'W 踩車 · S 煞車／後退 · A / D 轉向 · E 泊車');
      }
    }
    if(q.mode==='off'&&!q.grip){
      const {kind,x,z,a,d,lean}=q,parked={kind,x,z,a,d,lean,steer:0};
      if(take)v.parked={...v.parked,[kind]:parked};
      else roadBikes.get(kind).base=parked;
      showCycle(roadBikes.get(kind),parked);
      delete v.ride;v.gait=0;
    }
    dirty=true;
  }
  // Three full-scale bikes. Build in local metres, along +X.
  // Batch tubes, spokes and wheel guards into one indexed surface per finish.
  function parkCycles(){
    const V=(...a)=>new T.Vector3(...a),up=V(0,1,0),tau=2*Math.PI;
    const steel=0xd3d6d6,alloy=0x868b8e,rubber=0x19191d,grip=0x252528,dark=0x37343a,
      white=0xf3f3e9,red=0xd7132c,wine=0x831124,teal=0x0b9985,rust=0x794832;
    const materials=new Map();
    const canvas=document.createElement('canvas');canvas.width=canvas.height=64;
    const ctx=canvas.getContext('2d'),fade=ctx.createRadialGradient(32,32,0,32,32,32);
    fade.addColorStop(0,'rgba(23,15,11,.79)');fade.addColorStop(1,'rgba(23,15,11,0)');
    ctx.fillStyle=fade;ctx.fillRect(0,0,64,64);
    const shadow=new T.MeshBasicMaterial({map:new T.CanvasTexture(canvas),transparent:true,depthWrite:false});
    const plane=new T.PlaneGeometry(1,1);
    for(const {kind,x,z} of parkedCycles){
      const cargo=kind==='cargo',giant=kind==='giant',paint=cargo?teal:giant?white:wine;
      const bike=new T.Group(),shadowGroup=new T.Group(),wheels=[],pedals=[];
      const sections=new Map(),all=new Map();
      let pivot=bike;
      function hinge(x,y,z,parent=bike){
        const group=new T.Group();group.position.set(x,y,z);parent.add(group);
        return group;
      }
      const crankPivot=hinge(-.071,.285,0),handle=hinge(.35,.79,0);
      scene.add(shadowGroup);
      bike.name='Market · '+kind;bike.position.set(x,-.248,z);
      // Turn the open end of the delivery bed towards the shop.
      if(cargo)bike.rotation.y=Math.PI;
      scene.add(bike);
      function shade(dx,dz,w,h){
        const m=new T.Mesh(plane,shadow);
        m.rotation.x=-Math.PI/2;m.position.set(dx,0,dz);m.scale.set(w,h,1);shadowGroup.add(m);
      }
      shade(0,0,2.16,cargo?.81:.45);
      function part(g,c,center){
        if(center)g.translate(...center);
        if(!sections.has(pivot))sections.set(pivot,new Map());
        const batches=sections.get(pivot);
        const b=batches.get(c)||{p:[],n:[],i:[]},base=b.p.length/3;
        for(const i of g.index.array)b.i.push(base+i);
        b.p.push(...g.attributes.position.array);b.n.push(...g.attributes.normal.array);
        batches.set(c,b);g.dispose();
      }
      function rod(a,b,r,c=steel,endR=r){
        const d=V(...b).sub(V(...a)),len=d.length();
        const g=new T.CylinderGeometry(endR,r,len,r<.005?5:12);
        g.applyQuaternion(new T.Quaternion().setFromUnitVectors(up,d.normalize()));
        part(g,c,V(...a).lerp(V(...b),.5).toArray());
      }
      function tube(points,r,c=steel){
        part(new T.TubeGeometry(new T.CatmullRomCurve3(points.map(a=>V(...a))),points.length*4,r,8),c);
      }
      const box=(p,size,c)=>part(new T.BoxGeometry(...size),c,p);
      const oval=(p,size,c)=>part(new T.SphereGeometry(1,18,10).scale(...size),c,p);
      const hoop=(p,r,t,c)=>part(new T.TorusGeometry(r,t,7,64),c,p);
      // Wrap the lettering round the visible half of the tube.
      function decal(a,b,r,text,ink){
        const map=document.createElement('canvas');map.width=1024;map.height=160;
        const pen=map.getContext('2d');pen.font='italic 900 132px Arial, sans-serif';
        pen.scale(962/pen.measureText(text).width,1);pen.fillStyle=ink;pen.fillText(text,8,126);
        const tex=new T.CanvasTexture(map);tex.colorSpace=T.SRGBColorSpace;tex.anisotropy=4;
        const face=cargo?1:-1;
        const u=V(...(cargo?b:a)),v=V(...(cargo?a:b)),len=u.distanceTo(v),axis=v.clone().sub(u).normalize();
        const across=V(0,0,face).cross(axis),g=new T.PlaneGeometry(1,1,1,16);
        const pos=g.attributes.position;
        for(let i=0;i<pos.count;i++){
          const angle=pos.getY(i)*2.15;
          const p=u.clone().addScaledVector(axis,(pos.getX(i)+.5)*len).addScaledVector(across,r*Math.sin(angle));
          pos.setXYZ(i,p.x,p.y,p.z+face*r*Math.cos(angle));
        }
        g.computeVertexNormals();
        bike.add(new T.Mesh(g,new T.MeshStandardMaterial({map:tex,transparent:true,depthWrite:false,roughness:.4})));
      }
      const mudguard=0x484240;
      let seed=1437;
      function random(){
        seed=(Math.imul(seed,1664525)+1013904223)>>>0;
        return seed/4294967296;
      }
      // Tangent normals + packed occlusion/roughness. Keep print ink flat and
      // vary the grain of fibre and enamel independently from the artwork.
      function surfaceDetail(mat){
        const src=mat.map.image,paper=src.width===640,deck=src.width===768;
        const n=256,mask=document.createElement('canvas');
        mask.width=mask.height=n;
        const p=mask.getContext('2d');
        p.drawImage(src,0,0,n,n);
        const base=p.getImageData(0,0,n,n).data,relief=new Float32Array(n*n);
        const normal=p.createImageData(n,n),orm=p.createImageData(n,n);
        let state=0x41099;
        for(let y=0,k=0;y<n;y++)for(let x=0;x<n;x++,k++){
          state=(Math.imul(state,1664525)+1013904223)>>>0;
          const grain=state/4294967296-.5,i=k*4;
          const wear=paper?0:Math.min(1,Math.max(0,1-(base[i+1]-base[i])/125));
          const edge=Math.min(x,y,255-x,255-y);
          const seam=deck?Math.exp(-edge*.24):paper?Math.exp(-edge*.44):0;
          relief[k]=paper?.055*Math.sin(x*.7854)+grain*.084:grain*.10-wear*.29;
          orm.data[i]=255-48*seam-23*wear;
          orm.data[i+1]=paper?234+grain*36:163+65*wear+grain*50;
          orm.data[i+2]=orm.data[i+3]=255;
        }
        for(let y=0,k=0;y<n;y++)for(let x=0;x<n;x++,k++){
          const a=relief[y*n+((x+255)&255)]-relief[y*n+((x+1)&255)];
          const b=relief[((y+1)&255)*n+x]-relief[((y+255)&255)*n+x];
          const gain=127/Math.hypot(a,b,1);
          normal.data.set([128+a*gain,128+b*gain,128+gain,255],k*4);
        }
        function dataTexture(im){
          const c=document.createElement('canvas');c.width=c.height=n;
          c.getContext('2d').putImageData(im,0,0);
          const tex=new T.CanvasTexture(c);
          tex.wrapS=tex.wrapT=mat.map.wrapS;return tex;
        }
        mat.normalMap=dataTexture(normal);
        mat.aoMap=mat.roughnessMap=mat.metalnessMap=dataTexture(orm);
        mat.roughness=paper?.98:deck?.93:.84;
        return mat;
      }
      function printSurface(width,height,draw,roughness=.9){
        const c=document.createElement('canvas');
        c.width=width;c.height=height;
        draw(c.getContext('2d'),width,height);
        const map=new T.CanvasTexture(c);
        map.colorSpace=T.SRGBColorSpace;map.anisotropy=4;
        const mat=new T.MeshStandardMaterial({map,roughness});
        return cargo&&[640,768].includes(width)?surfaceDetail(mat):mat;
      }
      function panel(at,width,height,mat,yaw=0,pitch=0){
        const m=new T.Mesh(new T.PlaneGeometry(width,height),mat);
        m.rotation.set(pitch,yaw,0);m.position.set(...at);bike.add(m);
      }
      function flecks(p,w,h,count,colors,size){
        for(let i=0;i<count;i++){
          p.fillStyle=colors[i%colors.length];
          const x=random()*w,y=random()*h,r=.3+random()**3*size;
          p.fillRect(x,y,r,r*(.25+random()));
        }
      }
      function wear(p,w,h,n){
        for(let j=0;j<n;j++){
          const x=w*random(),y=h*random(),r=2+random()**3*21;
          for(let i=0;i<34;i++){
            const v=random()*r*.41;
            p.fillStyle=['#7864537f','#a9b3ab99','#493e3899','#979e91aa'][i%4];
            p.fillRect(x+(random()+random()-1)*r,y+(random()+random()-1)*r*.72,v,v*.66);
          }
        }
        flecks(p,w,h,9000,['#381f1429','#fff7df23','#23352e30'],2.4);
      }
      // Project the same chipped paint over every welded joint in local metres.
      function weathered(g,color){
        const pos=g.attributes.position,uv=new Float32Array(2*pos.count);
        for(let i=0;i<pos.count;i++){
          uv[i*2]=1.8*(pos.getX(i)+.73*pos.getZ(i));
          uv[i*2+1]=1.8*(pos.getY(i)-.84*pos.getZ(i));
        }
        g.setAttribute('uv',new T.BufferAttribute(uv,2));
        const f=printSurface(512,512,(p,w,h)=>{
          p.fillStyle=color===teal?'#12ad96':'#484444';p.fillRect(0,0,w,h);
          wear(p,w,h,color===teal?86:140);
        },.55);
        f.map.wrapS=f.map.wrapT=T.RepeatWrapping;f.metalness=.22;
        return surfaceDetail(f);
      }
      function wheel(cx,cz,R,rear){
        pivot=hinge(cx,R,cz);wheels.push(pivot);
        const center=[cx,R,cz],t=cargo?.024:.0135,deep=!giant&&rear&&!cargo;
        hoop(center,R-t,t,rubber);
        if(cargo){
          // Stagger the two chevron rows, leaving a shallow centre groove.
          for(let j=0;j<56;j++)for(const s of [-1,1]){
            const angle=(j+.18*s)*tau/56;
            const lug=new T.BoxGeometry(.005,.011,.021).rotateX(.52*s)
              .translate(R-.002,0,s*.009).rotateZ(angle);
            part(lug,grip,center);
          }
        }
        if(!giant&&!rear&&!cargo)hoop(center,R-.019,.0137,0xf4deb1);
        hoop(center,R-2*t-.004,.006,steel);
        const inner=R-2*t-(deep?.043:.019);
        part(new T.CylinderGeometry(R-2*t,inner,.019,64,1,true).rotateX(Math.PI/2),dark,[cx,R,cz-.0095]);
        part(new T.CylinderGeometry(inner,R-2*t,.019,64,1,true).rotateX(Math.PI/2),dark,[cx,R,cz+.0095]);
        hoop(center,inner,.003,dark);
        for(let j=0;j<32;j++){
          const a=j*tau/32,b=a+(j%4<2?1:-1)*.59;
          rod([cx+.019*Math.cos(b),R+.019*Math.sin(b),cz+(j%2?.026:-.026)],
            [cx+inner*Math.cos(a),R+inner*Math.sin(a),cz],.00115,cargo?alloy:steel);
        }
        rod([cx,R,cz-.057],[cx,R,cz+.057],.012,steel);
        for(const side of [-1,1]){
          rod([cx,R,cz+side*.023],[cx,R,cz+side*.029],.022,alloy);
          rod([cx,R,cz+side*.052],[cx,R,cz+side*.063],.009,dark);
        }
        rod([cx,R+inner,cz],[cx,R+inner-.021,cz],.0026,steel);
        shade(cx,cz,.44,.143);pivot=bike;
      }
      const R=cargo?.26:.339,front=cargo?.641:.505,rear=cargo?-.763:-.50;
      wheel(front,0,R,false);
      if(cargo){
        for(const side of [-1,1])wheel(rear,.363*side,R,true);
        rod([rear,R,-.371],[rear,R,.371],.018,dark);
      }else wheel(rear,0,R,true);
      const crank=[-.071,.285,0],post=[-.218,cargo?.608:.788,0];
      const fork=[.387,cargo?.597:.714,0],head=[.346,cargo?.693:.825,0];
      if(!cargo){
        rod(crank,post,.016,paint);
        rod(post,head,.016,paint);
        rod(fork,head,.021,paint);
        rod(crank,fork,.022,paint);
        if(giant){
          const along=t=>V(...crank).lerp(V(...fork),t).toArray();
          rod(along(.207),along(.892),.0227,red);
          decal(along(.842),along(.26),.0234,'GIANT','#ffffff');
          rod([-.165,.606,0],[-.153,.567,0],.0166,red);
          tube([[.551,.946,.205],[.445,.987,.166],[.27,.862,.065],[.209,.828,.024],[-.188,.797,.02],[-.30,.776,.026],[-.385,.694,0]],.0029,red);
        }else{
          decal([.24,.823,0],[-.046,.799,0],.0171,'handscrew','#f7c5ad');
        }
        for(const s of [-1,1]){
          const a=[rear,R,s*.045];
          rod(a,[-.208,.76,s*.012],.009,paint,.012);
          rod(a,[-.071,.285,s*.019],.012,paint);
          tube([[front,R,s*.047],[.459,.409,s*.041],[.402,.638,s*.039],[.38,.711,s*.012]],.013,giant?steel:wine);
          if(giant){
            rod([.404,.63,.036*s],[.414,.59,.038*s],.0146,red);
            rod([.413,.594,.038*s],[.41,.606,.037*s],.0149,white);
          }
        }
        rod([.39,.702,0],[.38,.729,0],.026,steel);
        pivot=handle;
        rod(head,[.32,.90,0],.015,steel);
        rod([.339,.835,0],[.333,.855,0],.023,dark);
        rod([.32,.90,0],[.421,.933,0],.016,steel);
        rod([.421,.933,-.164],[.421,.933,.164],.013,steel);
        for(const s of [-1,1]){
          if(giant){
            tube([[.421,.933,.16*s],[.43,.933,.19*s],[.49,.93,.205*s],[.537,.916,.205*s],[.552,.867,.205*s],[.518,.816,.205*s],[.411,.786,.205*s]],.016,rubber);
            tube([[.5,.929,.205*s],[.55,.949,.205*s],[.569,.981,.205*s]],.019,grip);
            tube([[.559,.949,.21*s],[.577,.91,.21*s],[.557,.838,.21*s]],.006,alloy);
          }else{
            tube([[.421,.933,.162*s],[.424,.933,.203*s],[.47,.944,.214*s],[.527,.979,.214*s],[.596,.997,.214*s]],.016,rubber);
            rod([.417,.925,.15*s],[.476,.889,.184*s],.005,steel);
          }
        }
        if(giant){
          tube([[.568,.979,-.205],[.46,1.009,-.105],[.28,.878,-.055],[.39,.7,0]],.0028,red);
          pivot=bike;
          rod([-.266,.678,0],[-.385,.698,0],.005,dark);
          for(const cx of [front,rear]){
            const base=cx>0?.39:-.385;
            tube([[base,.646,-.036],[base,.7,0],[base,.646,.036]],.008,dark);
          }
        }
      }else{
        // Low step-through frame, black swept bars, silver brake levers and enclosed drive.
        rod([.416,.529,0],head,.023,teal);
        tube([crank,[.084,.282,0],[.178,.31,0],[.26,.386,0],[.409,.562,0]],.032,teal);
        tube([[-.129,.48,0],[.037,.452,0],[.167,.446,0],[.277,.413,0]],.011,teal);
        rod(crank,post,.018,teal);
        rod([.36,.65,0],[.337,.742,0],.017,dark);
        rod([.351,.679,0],[.346,.705,0],.022,steel);
        rod([.337,.732,-.055],[.337,.732,.055],.018,grip);
        for(const s of [-1,1]){
          pivot=bike;
          tube([[front,R,.047*s],[.551,.325,.041*s],[.457,.478,.037*s],[.415,.546,.017*s]],.014,teal);
          pivot=handle;
          tube([[.338,.732,.033*s],[.337,.751,.094*s],[.35,.806,.126*s],
                [.35,1.042,.215*s],[.326,1.081,.241*s],[.235,1.083,.281*s]],.012,grip);
          rod([.282,1.082,.26*s],[.151,1.081,.311*s],.017,rubber);
          for(let i=0;i<10;i++){
            const gripAt=t=>[.282-.131*t,1.082-.001*t,(.26+.051*t)*s];
            rod(gripAt(i/10),gripAt(i/10+.024),.018,grip);
          }
          rod([.295,1.082,.254*s],[.279,1.082,.26*s],.019,steel);
          tube([[.291,1.081,.255*s],[.314,1.043,.283*s],[.224,1.04,.336*s],[.187,1.036,.351*s]],.005,steel);
          tube([[.304,1.043,.267*s],[.438,.956,.135*s],[.386,.74,.062*s],[.45,.507,.04*s]],.0028,rubber);
        }
        oval([.3,1.102,-.24],[.026,.018,.026],alloy);
        rod([.3,1.079,-.24],[.3,1.095,-.24],.024,grip);
        pivot=bike;
        rod([.42,.526,-.042],[.42,.526,.042],.011,alloy);
        for(const s of [-1,1])rod([.42,.526,.04*s],[.472,.444,.037*s],.006,steel);
        // Chain case on the drive side.
        rod([-.071,.285,-.072],[-.071,.285,-.081],.102,grip);
        rod([-.071,.285,-.081],[-.071,.285,-.084],.084,dark);
        tube([[rear,.296,-.073],[-.45,.335,-.073],[-.169,.365,-.073],[-.071,.375,-.073]],.017,grip);
        const a=-1.13,b=-.321,lo=.314,deck=lo+.011,zRail=.292;
        box([(a+b)/2,lo,0],[b-a,.022,.613],teal);
        box([a+.008,lo-.013,0],[.019,.022,.615],teal);
        // Weathered loading floor. The back edge is intentionally unobstructed.
        const floorPaint=printSurface(768,576,(p,w,h)=>{
          p.fillStyle='#23ac91';p.fillRect(0,0,w,h);
          wear(p,w,h,690);
          for(let i=0;i<95;i++){
            const x=random()*w,y=random()*h;
            p.strokeStyle=['#c6c0a892','#4234277d','#6c706681'][i%3];p.lineWidth=.5+random()*1.2;
            p.beginPath();p.moveTo(x,y);p.lineTo(x+random()*160-65,y+random()*98-42);p.stroke();
          }
          // Contact shadow under the freight and along the inside of the deck.
          p.shadowBlur=17;p.shadowColor='#16281f';
          p.fillStyle='#384035';p.fillRect(326,33,389,233);p.fillRect(267,272,440,272);
          p.shadowBlur=0;p.strokeStyle='#4d362ca1';p.lineWidth=6;p.strokeRect(0,0,w,h);
        },.66);
        panel([(a+b)/2,deck+.0003,0],b-a,.612,floorPaint,0,-Math.PI/2);
        // Single upright headboard with a central brace. No longitudinal top rails.
        const x0=b-.008;
        tube([[x0,deck,-zRail],[x0,.42,-zRail],[x0,.656,-zRail],[x0,.71,-.28],[x0,.74,-.234],[x0,.74,-.178],
              [x0,.74,.178],[x0,.74,.234],[x0,.71,.28],[x0,.656,zRail],[x0,.42,zRail],[x0,deck,zRail]],.0125,teal);
        rod([x0,.648,-zRail],[x0,.648,zRail],.013,teal);
        rod([x0,.648,0],[-.201,.571,0],.015,teal);
        rod([x0,.648,0],[x0,deck,0],.011,teal);
        for(const s of [-1,1]){
          const z=s*zRail;
          rod([-.071,.285,.026*s],[rear,R,.206*s],.014,teal);
          rod([-.197,.565,.012*s],[b,.317,.198*s],.015,teal);
          box([(a+b)/2,lo-.023,.18*s],[b-a-.024,.025,.032],teal);
          box([rear,R+.019,.18*s],[.071,.045,.048],dark);
          box([(a+b)/2,deck+.004,.304*s],[b-a,.012,.008],teal);
          // Short, wheel-height mesh panels only, ending before the open tail.
          const left=rear-.268,right=rear+.268,yTop=.546;
          tube([[left,deck,z],[left,.473,z],[left+.012,.52,z],[left+.051,yTop,z],[left+.102,yTop,z],
                [right-.102,yTop,z],[right-.051,yTop,z],[right-.012,.52,z],[right,.473,z],[right,deck,z]],.0115,teal);
          rod([left,deck+.005,z],[right,deck+.005,z],.005,teal);
          for(let k=1;k<17;k++){
            const x=left+(right-left)*k/17;
            rod([x,deck,z],[x,yTop-(k===1||k===16?.011:0),z],.0018,0x23594d);
          }
          for(let k=1;k<7;k++){
            const y=deck+(yTop-deck)*k/7;
            rod([left,y,z],[right,y,z],.0018,0x23594d);
          }
          for(const x of [left,right,x0])box([x,deck+.002,z],[.038,.005,.027],alloy);
          // Short curved steel mudguard, hub stays and faded ties at the crown.
          const guard=new T.TorusGeometry(.281,.009,9,38,2.38);
          guard.scale(1,1,4.48).rotateZ((Math.PI-2.38)/2);
          part(guard,mudguard,[rear,R,s*.363]);
          for(const end of [-1,1]){
            rod([rear,R,s*.396],[rear+end*.253,R+.121,s*.392],.0035,dark);
            rod([rear+end*.253,R+.121,s*.392],[rear+end*.253,R+.121,s*.33],.004,dark);
          }
          rod([rear-.092,.516,s*.292],[rear-.092,.524,s*.362],.006,dark);
          for(const dir of [-1,1]){
            tube([[rear-.125+dir*.017,.508,s*.325],[rear-.104,.53,s*.36],
                  [rear-.10-dir*.024,.51,s*.405]],.003,dir===1?0xb6736b:0xdfc5a5);
          }
          oval([rear-.105,.534,s*.36],[.01,.008,.009],0xd9b89b);
          tube([[rear-.104,.535,s*.36],[rear-.119,.543,s*.382],[rear-.141,.526,s*.4]],.003,0xb68b7b);
        }
        // The loading arrangement follows the rear view, with the back third clear.
        function cartonPrint(lamb){
          return printSurface(640,544,(p,w,h)=>{
            const write=(v,x,y,font,color,max=w)=>{
              p.font=font;p.fillStyle=color;p.fillText(v,x,y,max);
            };
            if(lamb){
              p.fillStyle='#d4c199';p.fillRect(0,0,w,h);
              const green=p.createLinearGradient(0,0,0,h);
              green.addColorStop(0,'#40672d');green.addColorStop(.27,'#58863d');green.addColorStop(1,'#457133');
              p.fillStyle=green;p.fillRect(15,4,618,527);
              for(let i=0;i<19;i++){p.fillStyle='#d0bc8b';p.fillRect(11,9+i*28,8+random()*8,13);}
              ['NEW','ZEALAND','LAMB'].forEach((word,i)=>write(word,44,115+i*87,'900 84px Georgia,serif','#eddfa9',397));
              p.fillStyle='#182129';p.fillRect(487,48,137,214);
              p.strokeStyle='#ddd6b8';p.lineWidth=3;
              p.beginPath();p.arc(555,110,39,0,2*Math.PI);p.stroke();
              p.beginPath();p.moveTo(520,124);p.bezierCurveTo(535,73,578,126,588,84);p.bezierCurveTo(581,134,544,100,520,124);p.fillStyle='#eee2ca';p.fill();
              p.textAlign='center';
              ['SILVER','FERN','FARMS'].forEach((v,i)=>write(v,555,180+i*30,'30px Georgia,serif','#eee2ca',119));
              p.textAlign='left';write('100% MADE IN NEW ZEALAND',42,496,'bold 24px Arial','#1d291b',440);
              p.fillStyle='#47331f40';p.fillRect(0,0,w,24);
            }else{
              p.fillStyle='#edece0';p.fillRect(0,0,w,h);
              p.fillStyle='#73958265';
              for(let i=0;i<12;i++)for(let j=0;j<10;j++){
                const x=(i+.5*(j%2))*57,y=j*58;
                p.beginPath();p.ellipse(x,y,9,3,-.65,0,tau);p.fill();p.fillRect(x-9,y+4,3,3);
              }
              p.fillStyle='#c4ad75df';p.fillRect(260,0,118,132);
              p.fillStyle='#8a7452';p.beginPath();p.roundRect(256,108,127,37,17);p.fill();
              p.fillStyle='#393128';p.beginPath();p.roundRect(256,105,127,33,17);p.fill();
              // Prancing horse, with a flowing tail and a two-colour overprint.
              p.fillStyle='#11192a';
              p.fill(new Path2D('M134 254 L145 209 Q149 178 171 173 L170 151 L185 164 L196 150 L199 165 C256 153 248 226 313 241 C361 256 396 205 445 256 C483 272 528 230 557 301 C539 290 558 327 532 343 L529 325 L506 351 L509 323 Q474 315 452 283 Q453 326 428 336 L447 378 L425 420 L411 420 L425 379 L387 342 L355 368 L345 402 L324 402 L333 358 L362 317 Q289 329 257 293 L213 344 L177 368 L166 356 L199 325 L216 285 L176 295 L152 332 L136 325 L151 272 L200 260 Q197 229 185 214 L151 264 Z'));
              for(let i=0;i<13;i++){
                const x=203+4*i,y=167+i*4;
                p.beginPath();p.moveTo(x,y);p.quadraticCurveTo(x+14,y-18,x+43,y+9);p.lineTo(x+1,y+9);p.fill();
              }
              p.textAlign='center';p.lineJoin='round';p.font='900 56px Arial,sans-serif';p.lineWidth=6;
              p.strokeStyle='#eaf0dd';p.strokeText('HONGFA FRUIT',322,313,405);
              p.fillStyle='#202b57';p.fillText('HONGFA FRUIT',322,313,405);
              write('鴻　 發',503,109,'bold 32px serif','#84333d');
              p.strokeStyle='#253160';p.lineWidth=12;p.beginPath();p.moveTo(437,128);p.bezierCurveTo(481,154,527,96,566,128);p.stroke();
              write('深 圳 市 鴻 發 果 品',303,388,'bold 21px serif','#0c2233',304);
              p.textAlign='left';write('Grower code                     Packing code',76,439,'16px monospace','#293d43');
              p.strokeStyle='#26353d';p.lineWidth=1.6;p.strokeRect(68,419,510,96);
              for(const y of [443,473])p.strokeRect(68,y,510,.2);
              write('GRADE',76,465,'bold 18px Arial','#26353d');write('Cat 1',77,498,'bold 20px Georgia','#26353d');
              [48,56,64,72,80,88,100,113,125,138].forEach((v,i)=>{
                const x=145+i*43;p.strokeRect(x,443,.4,72);write(v,x+5,467,'bold 18px Arial','#233e42');
              });
              p.strokeStyle='#ad495a';p.lineWidth=3;p.beginPath();p.ellipse(211,494,9,17,-.1,0,tau);p.stroke();
            }
            flecks(p,w,h,8700,['#39241612','#fef6db30','#3a38291b'],2);
            for(let j=0;j<120;j++){
              const x=random()*w,y=random()*h;
              p.fillStyle='#68422049';
              if(j%2)p.fillRect(x,j%3?0:h-5,random()*17,random()*5);
              else p.fillRect(j%3?0:w-5,y,random()*6,random()*12);
            }
            const v=p.createLinearGradient(0,h-44,0,h);
            v.addColorStop(0,'#21190000');v.addColorStop(1,'#21190055');p.fillStyle=v;p.fillRect(0,h-44,w,44);
          });
        }
        function carton(x,z,depth,width,height,lamb){
          const paper=lamb?0x6b9546:0xeeeade,edge=lamb?0xc7b78b:0xc4ad75;
          const y=deck+height/2,top=deck+height;
          box([x,y,z],[depth,height,width],paper);
          for(const s of [-1,1])box([x,top+.001,z+s*width*.252],[depth,.003,width*.49],paper);
          const ink=cartonPrint(lamb);
          for(const s of [-1,1]){
            panel([x+s*(depth/2+.0006),y,z],width,height,ink,s*Math.PI/2);
            panel([x,y,z+s*(width/2+.0006)],depth,height,ink,s>0?0:Math.PI);
          }
          if(lamb){
            box([x,top-.004,z],[depth+.008,.012,width+.007],edge);
            box([x,top+.002,z],[depth-.001,.004,width-.003],0x8ba957);
            box([x,top+.004,z],[depth,.001,width*.13],0x758f46);
          }else{
            box([x,top+.003,z],[depth,.002,.055],edge);
            for(const dz of [-.015,.022])box([x,top+.0042,z+dz],[depth,.0006,.002],0xd3bd87);
            for(const s of [-1,1])box([x-.03,top+.003,z+.085*s],[depth*.56,.001,.014],0xb7806d);
          }
        }
        carton(-.60,-.151,.373,.232,.18,true);
        carton(-.61,.126,.453,.304,.287,false);
        // A shrink-wrapped 2 x 3 drinks pack on the smaller carton.
        const packX=-.669,packZ=-.151,base=deck+.185;
        const pack=printSurface(512,400,(p,w,h)=>{
          const g=p.createLinearGradient(0,0,0,h);
          g.addColorStop(0,'#9e1222');g.addColorStop(.12,'#ed3647');g.addColorStop(.5,'#c61029');g.addColorStop(1,'#8b1424');
          p.fillStyle=g;p.fillRect(0,0,w,h);
          p.fillStyle='#fffbf2';p.textAlign='center';p.font='italic bold 107px "Brush Script MT","Snell Roundhand",Georgia,serif';
          p.fillText('Coca-Cola',256,217,472);
          p.fill(new Path2D('M0 235 C177 336 278 151 512 244 C308 186 179 364 0 284 Z'));
          p.textAlign='left';p.font='bold 25px Arial';p.fillText('6 × 330 mL',38,364);
          p.fillStyle='#fff9e5';p.fillRect(412,315,39,46);p.fillStyle='#973347';p.fillRect(418,322,27,18);
          flecks(p,w,h,750,['#5d03121e','#ffebe72d'],2);
        },.38);
        for(let j=-1;j<=1;j++)for(const s of [-1,1]){
          const x=packX+.066*j,z=packZ+.033*s;
          rod([x,base,z],[x,base+.112,z],.0326,0xb61829);
          rod([x,base+.112,z],[x,base+.118,z],.032,0xc12939,.028);
          rod([x,base+.118,z],[x,base+.12,z],.028,steel);
          oval([x-.005,base+.12,z],[.011,.0018,.006],alloy);
        }
        box([packX,base+.055,packZ],[.197,.106,.129],0xbd1022);
        for(const s of [-1,1]){
          panel([packX+.099*s,base+.055,packZ],.13,.107,pack,s*Math.PI/2);
          panel([packX,base+.055,packZ+.066*s],.191,.105,pack,s>0?0:Math.PI);
        }
        box([packX,base+.12,packZ],[.195,.002,.103],0xd91a2e);
        for(const s of [-1,1]){
          box([packX+.097*s,base+.113,packZ],[.003,.015,.112],0xbb1b27);
          box([packX,base+.121,packZ+.012*s],[.042,.002,.01],grip);
        }
      }
      pivot=bike;
      // Seat clamp and rails, narrow racing saddle or wide sprung trike seat.
      const seat=cargo?.835:giant?.932:.957;
      const top=cargo?[-.274,seat-.045,0]:[-.259,seat-.04,0];
      rod(post,top,.013,cargo?rust:steel);
      rod(post,V(...post).lerp(V(...top),.1).toArray(),.021,alloy);
      for(const s of [-1,1])tube([[top[0]-.078,seat-.023,s*.041],[top[0],seat-.045,s*.019],[top[0]+.094,seat-.016,s*.014]],.004,steel);
      oval([top[0]-.031,seat,0],[.105,cargo?.045:.025,cargo?.112:.071],rubber);
      oval([top[0]+.048,seat-.004,0],[.104,cargo?.031:.017,cargo?.061:.031],rubber);
      if(kind==='wine'){
        rod([-.25,.877,0],[-.246,.86,0],.02,grip);
        oval([-.271,.867,0],[.015,.014,.018],red);
      }
      const drive=cargo?.087:.098;
      rod([crank[0],crank[1],-.058],[crank[0],crank[1],.052],.026,alloy);
      pivot=crankPivot;
      hoop([-.071,.285,-.054],drive,.008,cargo?dark:steel);
      hoop([-.071,.285,-.054],drive-.017,.004,alloy);
      for(let i=0;i<5;i++){
        const a=i*tau/5;
        rod([-.071,.285,-.055],[-.071+drive*Math.sin(a),.285+drive*Math.cos(a),-.055],.009,alloy);
      }
      pivot=bike;
      hoop([rear,R,-.054],.036,.006,dark);
      for(const s of [-1,1]){
        rod([rear,R+.036*s,-.054],[-.071,.285+drive*s,-.054],.0044,dark);
        pivot=crankPivot;
        const pedal=[-.071+.121*s,.285-.107*s,s*.076];
        rod([-.071,.285,s*.063],pedal,.014,cargo?dark:steel,.011);
        pivot=hinge(.121*s,-.107*s,0,crankPivot);pedals.push(pivot);
        rod(pedal,[pedal[0],pedal[1],s*.154],.007,steel);
        for(const side of [-1,1]){
          box([pedal[0]+side*.031,pedal[1],s*.119],[.012,.022,.094],rubber);
          box([pedal[0],pedal[1],s*.119+side*.041],[.068,.022,.012],rubber);
        }
      }
      for(const [node,batches] of sections)for(const [color,b] of batches){
        if(node===handle)all.set(color,b);
        const g=new T.BufferGeometry();
        g.setAttribute('position',new T.Float32BufferAttribute(b.p,3));
        g.setAttribute('normal',new T.Float32BufferAttribute(b.n,3));g.setIndex(b.i);
        const silver=color===steel||color===alloy,enamel=[white,red,wine,teal].includes(color);
        if(!materials.has(color))materials.set(color,new T.MeshStandardMaterial({
          color,roughness:silver?.28:enamel?.31:.71,metalness:silver?.77:enamel?.23:.06
        }));
        const finish=cargo&&(color===teal||color===mudguard)?weathered(g,color):materials.get(color);
        const offset=node.position.clone();
        if(node.parent===crankPivot)offset.add(crankPivot.position);
        if(node!==bike)g.translate(-offset.x,-offset.y,-offset.z);
        node.add(new T.Mesh(g,finish));
      }
      let stand;
      if(!cargo){
        stand=hinge(-.324,.31,-.055);
        const end=V(-.093,-.31,-.092);
        const strut=new T.Mesh(new T.CylinderGeometry(.006,.008,end.length(),8),materials.get(alloy));
        strut.quaternion.setFromUnitVectors(up,end.clone().normalize());strut.position.copy(end).multiplyScalar(.5);stand.add(strut);
        const tip=new T.Mesh(new T.SphereGeometry(.011,8,6),materials.get(rubber));tip.position.copy(end);tip.position.y+=.008;stand.add(tip);
      }
      registerRoadBike(kind,bike,all,{wheels,shadow:shadowGroup,crank:crankPivot,pedals,head:handle,radius:R,stand});
    }
  }
  parkCycles();


  // FM1 corridor. A sightline or a close-up is not a cutaway. Test each
  // solid separately so the air in the recessed doorway stays outside.
  const wallParts=new Set(),wallSections=[];
  function addWallSection(solids,fittings=[]){
    const parts=[...solids,...fittings];
    for(const part of parts)wallParts.add(part);
    wallSections.push({parts,volumes:solids.map(o=>new T.Box3().setFromObject(o))});
  }
  const corridorParts=re=>geometry.children.filter(o=>re.test(o.name));
  const rails=corridorParts(/^(Worn corridor kickboard|Wall mounted corridor rail|Short rail wall bracket)/);
  for(const wall of corridorParts(/^Market passage opposite masonry/)){
    const bounds=new T.Box3().setFromObject(wall);
    addWallSection([wall],rails.filter(o=>{
      const x=new T.Box3().setFromObject(o).getCenter(new T.Vector3()).x;
      return x>=bounds.min.x&&x<=bounds.max.x;
    }));
  }
  addWallSection(corridorParts(/^Market wing wall/),
    corridorParts(/^Market (?:wing skirting|handrail extension|handrail return|bracket)(?:\.|$)/));
  addWallSection(corridorParts(/^(Recessed passage masonry|Market service door)/),
    corridorParts(/^Service door (?:top trim|edge|handle)/));
  for(const piece of corridorParts(/^Market (?:reveal return|passage ceiling return|recess under soffit)/)){
    addWallSection([piece]);
  }
  function corridorMask(eye){
    const hidden=[];
    for(const {parts,volumes} of wallSections){
      if(volumes.some(box=>box.containsPoint(eye))){
        for(const part of parts)if(part.visible)hidden.push(part);
      }
    }
    return hidden;
  }
  // End FM1 corridor.


  const cutaway = overheadCutaway(geometry);
  const planHidden = geometry.children.filter(obj => {
    if (/^(Shop side structural wall|Glazed side wall tiles|Doorway floor drain|Steel drain grate slats)/.test(obj.name)) return false;
    const bounds = new T.Box3().setFromObject(obj);
    return bounds.min.y>1.24 || /^(Prep · |Preparation wall|Adjacent market|Market |Stall passage|Service door|Recessed passage|Raised guiding|Tactile paving|Worn corridor|Wall mounted corridor|Short rail wall)/.test(obj.name);
  });
  let plan = false, overheadOnly = [];
  const overhead = new T.OrthographicCamera(-4,4,4,-4,.03,40);
  const fill = new T.HemisphereLight('#fff8ec','#968d81',1.4);
  fill.visible = false;
  scene.add(fill);
  const center = pos(0,2.65,1.47);
  let overview = false;
  let azimuth = .37;
  let elevation = .90;
  let span = 8.1;
  let dirty=true;
  const $=id=>document.querySelector('#'+id);
  let quickPlan=false,editing=false, selected=catalog.chair, dragItem=null;
  const undo=[], redo=[];
  const worldPast=[],worldFuture=[];
  let worldBefore=null;
  const draftKey='fm1-arrangement-24';
  const initialCode=window.location?.hash?.match(/^#fm24=(.*)$/)?.[1]??'';
  const legacy=window.location?.hash?.match(/^#fm23=(.*)$/)?.[1];
  function convertOld(str){
    if(!str)return '';
    const delta={fish:230,saw:90,scale:15,meat:270};
    return str.split(';').flatMap(row=>{
      const [id,x,y,r]=row.split(',');
      if(!/^\d+$/.test(r))return [row];
      if(id==='saw'&&x==='-1604'&&y==='5155')return [];
      if(id==='rear'&&x==='-11'&&y==='5914')return [];
      if(id==='prep')return [['tap',-475],['machine',249]].map(([id,offset])=>{
        const [dx,dy]=spin(0,offset,+r);
        return [id,Math.round(+x+dx),Math.round(+y+dy),r].join(',');
      });
      return [[id,x,y,(+r+360-(delta[id]||0))%360].join(',')];
    }).join(';');
  }
  const defaultKey='fm1-default-layout-v24';
  function defaultLayout(){
    try{const p=JSON.parse(localStorage.getItem(defaultKey));return typeof p?.code==='string'?p:null}catch{return null}
  }
  const fromLink=/^#fm2[34]=/.test(window.location?.hash||'');
  const loaded=restoreLayout(fromLink?(initialCode||convertOld(legacy)):(defaultLayout()?.code||''));
  const applyLayout=layoutTransforms(geometry);
  const picker=$('pieces'),readout=$('measures'),notice=$('editHint');
  let wallsOnly=false;
  function showPieces(walls){
    wallsOnly=walls;picker.options.length=0;
    for(const p of items)if(p.wall===walls)picker.add(new Option(p.name,p.id));
    $('editWalls').textContent=walls?'物件':'牆身';
  }
  showPieces(false);
  $('editWalls').onclick=()=>{showPieces(!wallsOnly);selected=wallsOnly?catalog.boardWall:catalog.chair;drawLayout()};

  const outline=new T.Mesh(new T.PlaneGeometry(1,1),new T.MeshBasicMaterial({
    color:0xffc857,depthTest:false,depthWrite:false,transparent:true,opacity:.17}));
  const rim=new T.LineSegments(new T.EdgesGeometry(outline.geometry),new T.LineBasicMaterial({
    color:0xffd576,depthTest:false,depthWrite:false,transparent:true}));
  outline.renderOrder=5000;rim.renderOrder=5001;
  const indicator=new T.Group();
  indicator.add(outline,rim);
  // In plan view the pan hides the scale dial. Show its facing direction explicitly.
  const tipGeo=new T.BufferGeometry();
  tipGeo.setAttribute('position',new T.Float32BufferAttribute([.11,0,0, -.065,.088,0, -.065,-.088,0],3));
  const tip=new T.Mesh(tipGeo,new T.MeshBasicMaterial({color:0xffd576,side:T.DoubleSide,
    depthTest:false,depthWrite:false,transparent:true}));
  const border=new T.Mesh(tipGeo,new T.MeshBasicMaterial({color:0x282015,side:T.DoubleSide,
    depthTest:false,depthWrite:false,transparent:true}));
  tip.renderOrder=5003;border.renderOrder=5002;
  indicator.add(border,tip);
  const facing={actor1:-90,actor2:-90,actor3:-90,actor4:-90,chair:180,scale:0,calculator:-90,counter:0,machine:180,tap:180,rear:-90,upright:180,saw:-90,fish:90};
  indicator.visible=false;
  scene.add(indicator);
  const treeGroup=new T.Group(),bulbs=[],spark=new T.PointLight(0xffb958,0,1.9);
  scene.add(treeGroup);treeGroup.add(spark);spark.position.y=.86;
  let treeLoad,treeTime=0;
  const garlands=new T.Group();
  scene.add(garlands);garlands.visible=false;
  const twinkle=[];
  function makeGarlands(){
    let seed=20261225;
    const rng=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296);
    const v=(x,y,z)=>new T.Vector3(x,y,z),dummy=new T.Object3D();
    const pine=[],fruit=[],baubles=[],gold=[],light=[[],[],[],[]];
    const evergreen=[0x133923,0x205034,0x326340,0x144733,0x497749];
    const add=(arr,p,w,h,d,angle=0,c=0xffffff,bend=0)=>arr.push([p,w,h,d,angle,c,bend]);
    const red=new T.MeshStandardMaterial({color:0xb40f21,roughness:.32,metalness:.14});
    const brass=new T.MeshStandardMaterial({color:0xffc25e,metalness:.62,roughness:.24});
    const sphere=new T.SphereGeometry(1,12,9);
    function batch(data,geo,mat){
      const mesh=new T.InstancedMesh(geo,mat,data.length);
      data.forEach(([p,x,y,z,a,c,r],i)=>{
        dummy.position.copy(p);dummy.scale.set(x,y,z);dummy.rotation.set(r,0,a);
        dummy.updateMatrix();mesh.setMatrixAt(i,dummy.matrix);mesh.setColorAt(i,new T.Color(c));
      });
      garlands.add(mesh);
    }
    function strand(path,count,scale=1){
      for(let j=0;j<=count;j++){
        const p=path(j/count);
        for(let k=0;k<9;k++){
          const a=rng()*6.28,r=.058*scale*rng();
          add(pine,p.clone().add(v(-Math.sin(a)*r,Math.cos(a)*r,rng()*.07*scale)),.019*scale,(.058+rng()*.077)*scale,.017*scale,a,evergreen[Math.floor(rng()*5)],rng()-.5);
        }
        if(j%4===0)add(light[j/4%4],p.clone().add(v(0,.033*Math.cos(j),.11*scale)),.016,.016,.016);
        if(j%13===0){
          const f=p.clone().add(v(0,-.064*scale,.093*scale)),r=(j%26?.052:.042)*scale;
          add(j%26?baubles:gold,f,r,r,r);
          add(gold,f.clone().add(v(0,r,0)),.014,.021,.014);
        }
        if(j%11===3)for(let k=0;k<3;k++)add(fruit,p.clone().add(v(.03*Math.sin(k*2),.022*Math.cos(k*2),.092)),.019,.019,.019);
      }
    }
    strand(t=>v(-1.96+3.92*t,2.76-.22*Math.abs(Math.sin(2*Math.PI*t)),.294),154);
    for(const s of [-1,1])strand(t=>v(s*1.923,2.78-2.61*t,.22),95,.82);
    strand(t=>v(.253*Math.cos(t*6.28),2.467+.253*Math.sin(t*6.28),.43),72,.8);
    for(const s of [-1,1]){
      add(baubles,v(.091*s,2.25,.53),.117,.068,.043,.3*s);
      add(baubles,v(.058*s,2.145,.508),.041,.10,.016,.38*s);
    }
    add(gold,v(0,2.24,.588),.049,.049,.036);
    const star=new T.Shape();
    for(let i=0;i<10;i++){const a=i*Math.PI/5,r=i%2?.039:.089;star[i?'lineTo':'moveTo'](r*Math.sin(a),r*Math.cos(a))}
    star.closePath();
    const starGeo=new T.ExtrudeGeometry(star,{depth:.014,bevelSize:.003,bevelThickness:.002,bevelSegments:2});
    for(const x of [-1.47,-.95,-.49,0,.49,.95,1.47]){
      const y=!x?2.475:Math.abs(x)<.6?2.37:Math.abs(x)>1.2?2.22:2.13;
      const m=new T.Mesh(starGeo,brass);m.position.set(x,y,.452);garlands.add(m);
      add(gold,v(x,(2.64+y)/2,.45),.0025,(2.64-y)/2,.0025);
    }
    for(let i=0;i<3;i++){
      const curve=t=>v(-1.96+3.92*t,2.835-.36*Math.sin(t*Math.PI),-.62-i*1.48);
      const cable=new T.TubeGeometry(new T.CatmullRomCurve3(Array.from({length:13},(_,j)=>curve(j/12))),36,.004,4,false);
      garlands.add(new T.Mesh(cable,new T.MeshStandardMaterial({color:0x213321})));
      for(let j=1;j<25;j++){
        const p=curve(j/25);add(gold,p,.01,.021,.01);
        add(light[(j+i)%4],p.clone().add(v(0,-.032,0)),.020,.03,.02);
      }
    }
    batch(pine,new T.ConeGeometry(1,2,5),new T.MeshStandardMaterial({roughness:.86}));
    batch(gold,sphere,brass);batch(fruit,sphere,red);batch(baubles,sphere,red);
    light.forEach((set,i)=>{
      const m=new T.MeshStandardMaterial({color:0xffe99c,emissive:i===2?0xff611e:0xffb940});
      twinkle.push(m);batch(set,sphere,m);
    });
    const glow=new T.PointLight(0xffac47,1,2.6);glow.position.set(.03,2.33,.61);garlands.add(glow);garlands.userData.glow=glow;
  }
  function festiveLights(t){
    twinkle.forEach((m,i)=>m.emissiveIntensity=festiveLit?2.6+2.17*Math.sin(t*2.6+i*1.57):0);
    if(garlands.userData.glow)garlands.userData.glow.intensity=festiveLit?1.04:0;
  }
  function season(on,lit=true,withTree=true){
    if(festive===on&&festiveLit===lit&&seasonTree===withTree)return;
    seasonTree=withTree;
    festive=on;festiveLit=lit;
    if(on&&!twinkle.length)makeGarlands();
    garlands.visible=on;syncTree();dirty=true;
    $('xmas').setAttribute('aria-pressed',String(on));
    $('xmasState').textContent=on?'已開':'已關';
  }

  function buildTree(fir){
    fir.scale.setScalar(1.8);fir.position.y=.9;fir.updateMatrixWorld(true);
    treeGroup.add(fir);
    const gold=new T.MeshStandardMaterial({color:0xf3bb4b,metalness:.52,roughness:.32});
    const edge=new T.MeshStandardMaterial({color:0xffecb0,roughness:.48});
    const add=(group,g,m,x,y,z)=>{
      const o=new T.Mesh(g,m);o.position.set(x,y,z);group.add(o);return o;
    };
    const box=(p,w,h,d,m,y)=>add(p,new T.BoxGeometry(w,h,d),m,0,y,0);
    for(const [x,z,w,h,d,angle,color] of [[-.207,.105,.194,.179,.16,.28,0xa62229],[.113,.219,.204,.123,.15,-.19,0x164839],[.236,.024,.139,.205,.134,-.42,0xd59d58],[-.047,.245,.124,.104,.111,.26,0xeddeb9],[-.12,-.19,.158,.184,.143,.23,0x88222c]]){
      const p=new T.Group();p.position.set(x,.006,z);p.rotation.y=angle;treeGroup.add(p);
      const wrap=new T.MeshStandardMaterial({color,roughness:.48});
      const ribbon=color===0xeddeb9?new T.MeshStandardMaterial({color:0x9c1317}):color===0xd59d58?edge:gold;
      box(p,w,h,d,wrap,h/2);box(p,w+.005,.026,d+.005,wrap,h-.013);
      box(p,.022,h+.005,d+.007,ribbon,h/2);box(p,w+.008,h+.006,.023,ribbon,h/2);
      for(const side of [-1,1]){
        const bow=add(p,new T.TorusGeometry(.021,.004,5,16),ribbon,side*.022,h+.014,0);
        bow.scale.set(1.28,.55,1);bow.rotation.z=side*.45;
      }
    }
    const star=new T.Shape();
    for(let k=0;k<10;k++){
      const angle=k*Math.PI/5,r=k%2?.047:.109;
      star[k?'lineTo':'moveTo'](Math.sin(angle)*r,Math.cos(angle)*r);
    }
    star.closePath();
    add(treeGroup,new T.CylinderGeometry(.007,.009,.155,10),gold,0,1.796,0);
    const topper=add(treeGroup,new T.ExtrudeGeometry(star,{depth:.014,bevelThickness:.003,bevelSize:.003,bevelSegments:2}),gold,0,1.87,-.007);
    const wire=[],pickerRay=new T.Raycaster(),unit=new T.SphereGeometry(.014,8,6);
    const spriteCanvas=document.createElement('canvas');spriteCanvas.width=spriteCanvas.height=64;
    const ctx=spriteCanvas.getContext('2d'),fade=ctx.createRadialGradient(32,32,0,32,32,32);
    fade.addColorStop(0,'#fff');fade.addColorStop(.24,'#ffffff6e');fade.addColorStop(1,'#ffffff00');
    ctx.fillStyle=fade;ctx.fillRect(0,0,64,64);
    const glow=new T.CanvasTexture(spriteCanvas);
    for(let i=0;i<=96;i++){
      const f=i/96,a=f*Math.PI*11,y=.345+1.35*f;
      const v=new T.Vector3(Math.cos(a),0,Math.sin(a));
      pickerRay.set(v.clone().multiplyScalar(.55).setY(y),v.clone().negate());
      const hit=pickerRay.intersectObject(fir,true)[0];
      const radius=hit?Math.hypot(hit.point.x,hit.point.z):.302*(1-f)+.04;
      const point=v.multiplyScalar(radius+.013).setY(y);wire.push(point);
      if(i%2)continue;
      const color=[0xffb432,0xff4422,0xffe19b,0x64d8ba,0xffc040,0xffefba][(i/2)%6];
      const mat=new T.MeshStandardMaterial({color,emissive:color,emissiveIntensity:0,roughness:.33});
      add(treeGroup,unit,mat,...point.toArray());
      const g=new T.Sprite(new T.SpriteMaterial({map:glow,color,blending:T.AdditiveBlending,opacity:0,depthWrite:false,transparent:true}));
      g.scale.setScalar(.116);g.position.copy(point);treeGroup.add(g);bulbs.push({mat,g});
    }
    add(treeGroup,new T.TubeGeometry(new T.CatmullRomCurve3(wire),240,.0025,4,false),new T.MeshStandardMaterial({color:0x263a25}),0,0,0);
    treeGroup.userData.star=topper;
    treeLights(0);dirty=true;
  }
  function treeIsLit(){return festive&&seasonTree?festiveLit:tree.enabled&&tree.lit}
  function treeLights(t){
    const lit=treeIsLit();
    if(festive)festiveLights(t);
    bulbs.forEach(({mat,g},i)=>{
      const v=lit?.57+.43*Math.sin(t*3.6+i*2.4):0;
      mat.emissiveIntensity=v*5;g.visible=lit;g.material.opacity=v*.9;
    });
    if(treeGroup.userData.star)treeGroup.userData.star.material.emissive.setHex(lit?0xb96d10:0);
    spark.intensity=lit?.37+.04*Math.cos(t*3):0;
  }
  function syncTree(){
    treeGroup.visible=tree.enabled||festive&&seasonTree;
    treeGroup.position.copy(tree.enabled?pos(tree.x,tree.y,support(tree.x,-tree.y)):pos(-1.61,-.83,-.25));treeGroup.rotation.y=tree.enabled?rad(tree.r):0;
    if(treeGroup.visible&&!treeLoad){
      const inline=$('firData');
      const bytes=inline?Promise.resolve(Uint8Array.from(atob(inline.textContent),c=>c.charCodeAt(0))):fetchAsset('tree.glb').then(r=>r.arrayBuffer()).then(b=>new Uint8Array(b));
      treeLoad=bytes.then(model).then(buildTree).catch(()=>{treeLoad=null;notifyShot('聖誕樹未載入，請再試。')});
    }
    treeLights(0);
    if(tree.enabled!==!!picker.querySelector('option[value="tree"]')&&!wallsOnly)showPieces(false);
    if(!tree.enabled&&selected===tree)selected=catalog.chair;
    $('treeAdd').textContent=tree.enabled?'揀返聖誕樹':'加入聖誕樹';
    $('treeRemove').hidden=$('treePower').hidden=!tree.enabled;
    $('treePower').textContent=tree.lit?'熄燈':'開燈';
  }
  const shelf=$('addShelf');
  $('addItem').onclick=()=>shelf.showModal();
  $('closeShelf').onclick=()=>shelf.close();
  function addTree(){
    if(shelf.open)shelf.close();
    saveChange(()=>{
      if(!tree.enabled){
        const choices=[[-.49,.57],[.7,.54],[.73,1.42],[.72,2.5],[.71,3.26],[.75,4.31]];
        for(let x=-1.5;x<1.6;x+=.24)for(let y=.46;y<5.95;y+=.23)choices.push([x,y]);
        const point=choices.find(([x,y])=>{
          relocate(tree,x,y,0);return canWalk(tree.x,-tree.y)&&!items.some(q=>intersects(q,tree));
        });
        if(!point){notifyShot('請先騰出空位');return}
        enableTree(true);tree.lit=quickPlan;
      }
      selected=tree;showPieces(false);
    });
    if(quickPlan){
      if(tree.enabled){center.copy(pos(tree.x,tree.y,0));orbit()}
    }else $('fitPlan').click();
  }
  $('treeAdd').onclick=addTree;
  $('treeRemove').onclick=()=>{shelf.close();saveChange(()=>enableTree(false))};
  $('treePower').onclick=()=>{shelf.close();saveChange(()=>tree.lit=!tree.lit)};
  function nearTree(){
    if(!player||studioOn||overview||!treeGroup.visible||camera.position.y>2.6)return false;
    const dx=treeGroup.position.x-camera.position.x,dz=treeGroup.position.z-camera.position.z,d=Math.hypot(dx,dz),v=camera.getWorldDirection(new T.Vector3());
    return d<3.15&&dx*v.x+dz*v.z>.44*d;
  }
  function switchTree(){
    if(!nearTree())return;
    if(festive&&seasonTree){festiveLit=!festiveLit;treeLights(0);dirty=true;return}
    tree.lit=!tree.lit;treeLights(0);dirty=true;
    try{localStorage.setItem(draftKey,encodeLayout());history.replaceState(null,'',location.pathname+location.search+'#fm24='+encodeLayout())}catch{}
    notifyShot(tree.lit?'聖誕樹已開燈':'聖誕樹已熄燈');
  }
  $('lightAction').onclick=switchTree;
  function treeTick(now){
    const b=$('lightAction');
    b.hidden=!nearTree();
    if(!b.hidden){
      const label=actionLabel(actionsHere().indexOf('tree'),'tree')+(treeIsLit()?'熄燈':'開燈');
      if(b.textContent!==label)b.textContent=label;
    }
    if(!reelBusy&&(festive&&festiveLit||treeIsLit())&&(now-treeTime>90||playing)){
      treeTime=now;treeLights(playing?positionTime():now/1000);dirty=true;
    }
  }

  function drawLayout(commit=true){
    syncTree();
    applyLayout(commit);
    dirty=true;
    const p=selected;
    indicator.visible=editing||quickPlan;
    if(quickPlan)syncQuickItems();
    indicator.position.copy(pos(p.x,p.y,2.3));
    indicator.rotation.set(-Math.PI/2,rad(p.angle+p.r),0,'YXZ');
    indicator.scale.set(p.w+.022,p.h+.022,1);
    const arrow=rad(facing[p.id]??0);
    for(const marker of [tip,border]){
      marker.visible=Object.hasOwn(facing,p.id);
      marker.rotation.z=arrow;
      marker.position.set(.41*Math.cos(arrow),.41*Math.sin(arrow),0);
      const size=(marker===tip?1:1.32)*Math.max(.23,Math.min(p.w,p.h,.50));
      marker.scale.set(size/(p.w+.022),size/(p.h+.022),1);
      if(Math.abs(Math.sin(arrow))>.5){
        marker.scale.set(size/(p.h+.022),size/(p.w+.022),1);
      }
    }
    const overlap=items.find(q=>intersects(p,q));
    for(const b of document.querySelectorAll('[data-move]'))if(b.dataset.move&&Number(b.dataset.move.split(',')[2]))b.disabled=['north','west','east'].includes(p.id);
    const color=overlap?0xff6745:0xffd576;
    rim.material.color.setHex(color);
    outline.material.color.setHex(color);
    if(p.wall!==wallsOnly)showPieces(p.wall);
    picker.value=p.id;
    readout.textContent='X '+p.x.toFixed(2)+'　Y '+p.y.toFixed(2)+' m　'+p.r+'°';
    $('undo').disabled=!undo.length;
    $('redo').disabled=!redo.length;
    notice.textContent=overlap?'同「'+overlap.name+'」重疊':p.wall?'拖牆身移位 · 內牆可旋轉':p.id==='scale'?'黃箭嘴指住磅面方向 · 雙指縮放':p.small?'枱面物件可獨立移動 · 雙指縮放':'拖物件執位 · WASD 平移圖則 · 雙指縮放';
  }
  function persistLayout(){
    const code=encodeLayout();
    try{localStorage.setItem(draftKey,code)}catch{}
    try{history.replaceState(null,'',location.pathname+'?view=edit#fm24='+code)}catch{}
    $('linkField').hidden=true;
  }
  function record(before){
    if(quickPlan){
      drawLayout();
      if(before!==encodeLayout()){checkpoint();saveProject()}
      return;
    }
    if(encodeLayout()!==before){
      undo.push(before);if(undo.length>5)undo.shift();
      redo.length=0;persistLayout();
    }
    drawLayout();
  }
  function saveChange(fn){const before=encodeLayout();fn();record(before)}
  function playback(from,to){
    if(!from.length)return;
    const state=from.pop();
    if(typeof state==='string'){
      to.push(encodeLayout());restoreLayout(state);persistLayout();
    }else{
      try{
        to.push(presetState());
        for(const [name,value] of state)value===null?localStorage.removeItem(name):localStorage.setItem(name,value);
        if(library.open)showVersions();
      }catch{storageError()}
    }
    drawLayout();
  }
  function focusItem(){
    center.copy(pos(selected.x,selected.y,0));
    span=selected.small ? .18 : .43;
    orbit();
  }
  picker.addEventListener('change',()=>{
    selected=catalog[picker.value];drawLayout();
    if(selected.small||span<.85)focusItem();
  });
  $('closer').onclick=focusItem;
  $('fitPlan').onclick=()=>{center.copy(pos(0,3.055,0));span=1;orbit()};
  $('undo').onclick=()=>playback(undo,redo);
  $('redo').onclick=()=>playback(redo,undo);
  $('resetLayout').onclick=()=>saveChange(()=>restoreLayout(''));
  $('lastDraft').onclick=()=>{
    try {
      const old=localStorage.getItem('fm1-arrangement-23');
      const code=localStorage.getItem(draftKey)??(old ? convertOld(old) : null);
      if(code===null){notice.textContent='呢部機未有已儲存擺位';return}
      saveChange(()=>restoreLayout(code));
      notice.textContent='已載入上次擺位';
    }catch{notice.textContent='瀏覽器未能讀取草稿'}
  };
  function changeItem(dx,dy,dr){
    const p=selected;
    if(quickPlan&&p.actor&&(actorLock||blocked(p.id)))return;
    const unit=p.small ? .005 : .01;
    saveChange(()=>relocate(p,p.x+dx*unit,p.y+dy*unit,p.r+dr));
  }
  document.querySelectorAll('[data-move]').forEach(b=>{
    b.onclick=()=>changeItem(...b.dataset.move.split(',').map(Number));
  });
  function shareLayout(){
    const url=new URL(window.location.href);
    url.search='?view=edit';
    url.hash='fm24='+encodeLayout();
    const field=$('linkField');
    function manual(){
      field.value=url.href;field.hidden=false;field.focus();field.select();
      notice.textContent='長按複製下面條連結，再貼返畀我';
    }
    if(url.protocol==='file:'){url.href='https://jonathanmacc-ai.github.io/FM1/?view=edit'+url.hash}
    if(!navigator.clipboard?.writeText){manual();return}
    navigator.clipboard.writeText(url.href).then(()=>{
      notice.textContent='已複製擺位連結，貼返落對話就得';
    },manual);
  }
  $('copyLayout').onclick=shareLayout;
  const library=$('library'),versionName=$('versionName'),versions=$('versions'),result=$('versionStatus');
  const versionKey='fm1-saved-layouts-v24';
  function presetState(){return [versionKey,defaultKey].map(k=>[k,localStorage.getItem(k)])}
  function savedPreset(before){
    if(JSON.stringify(presetState())===JSON.stringify(before))return;
    undo.push(before);if(undo.length>5)undo.shift();
    redo.length=0;drawLayout();
  }
  function readVersions(){
    const rows=JSON.parse(localStorage.getItem(versionKey)||'[]');
    if(!Array.isArray(rows))throw Error('invalid record');
    return rows;
  }
  function showVersions(){
    versions.replaceChildren();
    const def=defaultLayout();
    $('defaultName').textContent=def?'目前預設 · '+def.name:'目前預設 · 原裝擺位';
    $('clearDefault').hidden=!def;
    const rows=readVersions();
    if(!rows.length){
      const message=document.createElement('p');
      message.textContent='未有已儲存版本。可以先將而家嘅擺位儲低。';
      versions.append(message);
    }
    for(const row of rows){
      const line=document.createElement('div'),title=document.createElement('div');
      const time=document.createElement('small'),load=document.createElement('button');
      line.className='libraryHead';
      title.textContent=row.name;
      time.textContent=new Date(row.at).toLocaleString('zh-HK',{hour12:false});
      load.textContent='載入';
      load.onclick=()=>applyPreset(row);
      const use=document.createElement('button');
      use.textContent=def?.code===row.code&&def.name===row.name?'已設預設':'設為預設';
      use.onclick=()=>setDefault(row);
      title.append(time);line.append(title,load,use);versions.append(line);
    }
  }
  function storageError(){
    result.textContent='未能儲存，請用「複製擺位連結」保留版本。';
  }
  const lineup='actor4,-1110,-780,11,6;actor1,-370,-780,0,1;actor2,370,-780,0,5;actor3,1110,-780,350,9';
  function applyPreset(row){
    let ok=false;
    saveChange(()=>{ok=restoreLayout(row.code)});
    if(!ok){result.textContent='未能讀取呢個版本';return}
    library.close();$('fitPlan').click();
    notice.textContent='已載入「'+row.name+'」 · 可撳復原';
  }
  function layoutLibrary(loading){
    keys.clear();finishEdit();
    result.textContent='';versionName.value='';
    library.classList.toggle('loading',loading);
    $('libraryTitle').textContent=loading?'載入擺位預設':'儲存擺位';
    library.querySelector('p').textContent=loading?'揀一個擺位套用到圖則，撳「復原」可以返回原位。':'每次儲存都會保留舊版本。記錄只存喺呢個瀏覽器，換機請複製擺位連結。';
    const presets=$('presetList');
    presets.replaceChildren();presets.hidden=!loading;
    if(loading){
      const def=defaultLayout();
      const options=[
        {name:'原裝擺位',code:''},
        {name:'門口合照',code:lineup},
        {name:'聖誕佈置',code:'tree,-480,590,0,1;actor1,380,520,0,1;actor2,490,-680,0,6;actor3,1210,-670,350,7;actor4,-1180,-700,15,1'}
      ];
      if(def)options.unshift({name:'我的預設 · '+def.name,code:def.code});
      for(const row of options){
        const b=document.createElement('button');
        b.textContent=row.name;b.onclick=()=>applyPreset(row);presets.append(b);
      }
    }
    try{showVersions()}catch{storageError()}
    library.showModal();library.scrollTop=0;
  }
  $('saveLayout').onclick=()=>layoutLibrary(false);
  $('loadLayout').onclick=()=>layoutLibrary(true);
  $('exitLibrary').onclick=()=>library.close();
  $('versionForm').onsubmit=e=>{
    e.preventDefault();
    try{
      const rows=readVersions();
      const before=presetState(),name=versionName.value.trim()||'擺位 '+(rows.length+1);
      const code=encodeLayout();
      rows.unshift({name,at:Date.now(),code});
      localStorage.setItem(versionKey,JSON.stringify(rows));savedPreset(before);
      persistLayout();
      showVersions();
      versionName.value='';
      versionName.blur();
      result.textContent='已儲存「'+name+'」';
      notice.textContent=result.textContent;
    }catch{storageError()}
  };
  function setDefault(row,before){
    try{
      before??=presetState();
      if(row)localStorage.setItem(defaultKey,JSON.stringify(row));else localStorage.removeItem(defaultKey);
      savedPreset(before);showVersions();result.textContent=row?'下次開舖會用「'+row.name+'」':'下次開舖會用原裝擺位';
    }catch{storageError()}
  }
  $('makeDefault').onclick=()=>{
    try{
      const before=presetState(),rows=readVersions(),code=encodeLayout();
      const row={code,name:versionName.value.trim()||'擺位 '+(rows.length+1),at:Date.now()};
      rows.unshift(row);localStorage.setItem(versionKey,JSON.stringify(rows));setDefault(row,before);persistLayout();versionName.value='';
    }catch{storageError()}
  };
  $('clearDefault').onclick=()=>setDefault(null);
  const readDraft=$('lastDraft').onclick;
  $('lastDraft').onclick=()=>{library.close();readDraft()};

  // Reuse layout coordinates and placement constraints without driving the camera.
  const quickPick=$('quickPick'),hand=$('grabHand');
  let returnLarge=false;
  function quickMode(on,inline=false){
    if(on&&chosenLight)closeLights();
    if(on===quickPlan||on&&(!studioOn||playing||countdown||reelBusy))return;
    if(on){
      checkpoint();
      if(staged)arm(null);
      positionActors([],0);
      returnLarge=studio.classList.contains('large');
      if(returnLarge)studio.classList.remove('large');
      if(!inline){center.copy(pos(0,1.62,0));span=.91}
      // Turn the phone's default display into a selectable prop in place.
      if(festive&&seasonTree){
        if(!tree.enabled){enableTree(true);relocate(tree,-1.61,-.83,0)}
        tree.lit=festiveLit;season(true,festiveLit,false);
      }
      quickPick.replaceChildren();
      if(!items.includes(selected)||selected.actor&&(actorLock||blocked(selected.id)))selected=catalog.counter;
      wallsOnly=!!selected.wall;
    }else{
      finishEdit();
      if(returnLarge)studio.classList.add('large');
    }
    quickPlan=on;studio.inert=on;
    keys.clear();releaseStick();camDrag=null;
    document.body.toggleAttribute('data-quick',on);
    $('quickPanel').hidden=!on;
    pinLayer.visible=!on&&studioOn&&!live;
    if(on){drawLayout();quickPick.value=selected.id}
    else {indicator.visible=false;saveProject();checkpoint()}
    resize();dirty=true;
  }
  function syncQuickItems(){
    if(!quickPick.length||tree.enabled!==!!quickPick.querySelector('[value=tree]')){
      const available=[...(actorLock?[]:cast.filter(p=>!blocked(p.id))),...items.filter(p=>!p.actor)];
      quickPick.replaceChildren(...available.map(p=>new Option(p.name,p.id)));
    }
    quickPick.value=selected.id;
    const active=tree.enabled&&selected===tree;
    $('quickTree').textContent=tree.enabled?'揀聖誕樹':'＋ 聖誕樹';
    $('quickTree').setAttribute('aria-pressed',String(active));
    $('quickSeason').setAttribute('aria-pressed',String(festive));
    $('quickSeason').textContent=festive?'✓ 聖誕佈置':'＋ 聖誕佈置';
    $('quickPower').hidden=$('quickDelete').hidden=!active;
    $('quickPower').textContent=tree.lit?'熄燈':'開燈';
    $('quickInfo').textContent=active?'聖誕樹連禮物 · '+tree.r+'° · 拖動移位 · R 旋轉':'拖角色或物件移位　·　只改擺位，唔會加幀';
  }
  $('quickTree').onclick=addTree;
  $('quickPower').onclick=()=>{if(selected===tree)saveChange(()=>tree.lit=!tree.lit)};
  $('quickDelete').onclick=()=>{
    if(!quickPlan||dragItem||selected!==tree||!tree.enabled)return;
    saveChange(()=>enableTree(false));
  };
  $('quickSeason').onclick=()=>{
    if(!quickPlan||dragItem)return;
    checkpoint();season(!festive,true,false);drawLayout();saveProject();checkpoint();
  };
  $('quickPlan').onclick=()=>quickMode(true);
  $('quickEnd').onclick=()=>quickMode(false);
  $('quickRotateL').onclick=()=>changeItem(0,0,15);
  $('quickRotateR').onclick=()=>changeItem(0,0,-15);
  quickPick.onchange=()=>{
    selected=catalog[quickPick.value];drawLayout();
    center.copy(pos(selected.x,selected.y,0));orbit();quickPick.blur();
  };
  function grabVisual(e){
    if(!dragItem?.pick.actor)return;
    const box=gl.getBoundingClientRect();
    hand.hidden=false;gl.style.cursor='grabbing';
    hand.style.left=(e.clientX-box.left)+'px';hand.style.top=(e.clientY-box.top)+'px';
    hand.querySelector('span').textContent=dragItem.pick.name;
    dirty=true;
  }
  function dropVisual(){
    if(!dragItem)return;
    const p=dragItem.pick;
    if(p.actor&&p.rig){
      const v=p.rig.visual;
      v.rotation.x=v.rotation.z=0;v.scale.setScalar(1);
      placeActor(p);
    }
    hand.hidden=true;gl.style.cursor='grab';dirty=true;
  }
  function carryVisual(now){
    const p=dragItem?.pick;
    if(!p?.actor||!p.rig)return;
    // Suspend from the collar with a small pendulum motion, only in the plan.
    const v=p.rig.visual,t=(now-dragItem.at)/1000;
    const lift=T.MathUtils.smoothstep(t,0,.16);
    placeActor(p);
    v.position.y+=lift*.34;
    v.scale.setScalar(1+lift*.19);
    v.rotation.x=lift*(.41+.045*Math.sin(t*5));
    v.rotation.z=lift*.11*Math.sin(t*4.6);
    const neck=new T.Vector3(0,1.48,0).applyQuaternion(v.quaternion).multiplyScalar(v.scale.x);
    v.position.x-=neck.x;v.position.z-=neck.z;
    dirty=true;
  }
  function abortGrab(){
    if(!dragItem)return;
    const old=dragItem.before;
    dropVisual();dragItem=null;restoreLayout(old);drawLayout();
  }

  function editorPoint(e){
    const rect=gl.getBoundingClientRect();
    ray.setFromCamera(new T.Vector2((e.clientX-rect.left)/rect.width*2-1,
      1-(e.clientY-rect.top)/rect.height*2),overhead);
    ray.ray.intersectPlane(ground,point);
    return [point.x,-point.z];
  }
  function startEdit(e){
    if(dragItem){finishEdit();return}
    if(pointers.size!==1)return;
    const [x,y]=editorPoint(e);
    const pick=items.filter(p=>(quickPlan||p.wall===wallsOnly)&&distanceTo(p,x,y)<(p.wall?.10:p.actor?.045:.004))
      .sort((a,b)=>Number(!!b.actor)-Number(!!a.actor)||Number(b.small)-Number(a.small)||a.w*a.h-b.w*b.h)[0];
    if(!pick&&!wallsOnly){
      const wall=items.find(p=>p.wall&&distanceTo(p,x,y)<.055);
      if(wall){selected=wall;drawLayout()}return;
    }
    if(!pick||quickPlan&&pick.actor&&(actorLock||blocked(pick.id)))return;
    selected=pick;
    dragItem={id:e.pointerId,at:performance.now(),pick,ox:pick.x-x,oy:pick.y-y,before:encodeLayout()};
    drawLayout(false);grabVisual(e);
  }
  function finishEdit(){
    if(!dragItem)return;
    const {before,pick:p}=dragItem;
    if(p.actor&&before!==encodeLayout()){const v=safeSpot(pos(p.x,p.y,0));relocate(p,v.x,-v.z,p.r)}
    dropVisual();
    dragItem=null;
    record(before);
  }
  function moveEdit(e){
    const [x,y]=editorPoint(e);
    grabVisual(e);
    const step=$('tileSnap').checked&&!selected.actor&&!selected.small ? .231 : .001;
    const snap=(v,origin)=>origin+Math.round((v-origin)/step)*step;
    relocate(selected,snap(x+dragItem.ox,selected.x0),snap(y+dragItem.oy,selected.y0),selected.r);
    drawLayout(false);
  }
  const targetItem={staff:'staff',tap:'tap',slicer:'machine',dial:'scale',drawers:'counter',sundries:'fold',fish:'fish',trays:'trays',cartons:'trays',cuts:'meat',lid:'lid',lip:'meat',calculator:'calculator',scale:'scale',chair:'chair',stool:'stool',table:'fold',saw:'saw',equipment:'upright',latch:'upright',cards:'upright'};
  function safeSpot(v){
    if(canWalk(v.x,v.z))return v;
    for(let r=.04;r<5;r+=.04)for(let a=0;a<6.28;a+=.23){
      const x=v.x+r*Math.cos(a),z=v.z+r*Math.sin(a);
      if(canWalk(x,z))return new T.Vector3(x,v.y,z);
    }
    return pos(0,-1.4,1.57);
  }
  function movedView(id){
    const [p,t,title,fov]=views[id];
    const ob=catalog[targetItem[id]];
    if(!ob)return [safeSpot(p),t,title,fov];
    return [safeSpot(movePoint(ob,p)),movePoint(ob,t),title,fov];
  }
  drawLayout();

  const lock = document.querySelector('#look');
  const gl = renderer.domElement;
  function orbit() {
    const distance = 14;
    overhead.position.setFromSphericalCoords(distance, Math.PI/2-elevation, azimuth).add(center);
    overhead.lookAt(center);
    const aspect = camera.aspect;
    const half = plan ? Math.max(4.96,7.55*aspect)/Math.max(1,aspect)*span/2 : span/2;
    overhead.left = -half*Math.max(1,aspect);
    overhead.right = -overhead.left;
    overhead.top = half*Math.max(1,1/aspect);
    overhead.bottom = -overhead.top;
    overhead.updateProjectionMatrix();
    overhead.updateMatrixWorld();
    dirty = true;
  }

  const camera = new T.PerspectiveCamera(62,1,.012,38);
  camera.rotation.order = 'YXZ';
  dirty = true;
  let standardFov = 62;
  const keys = new Set();
  const stick = document.querySelector('#stick');
  const knob = stick.querySelector('.knob');
  const steering = new T.Vector2();
  let stickId = null;
  function releaseStick() {
    stickId = null;
    steering.set(0,0);
    knob.style.transform = '';
  }
  function steer(event) {
    if (event.pointerId !== stickId) return;
    const rect=stick.getBoundingClientRect();
    const radius=(rect.width-knob.offsetWidth)/2;
    steering.set(event.clientX-rect.left-rect.width/2,
      event.clientY-rect.top-rect.height/2).divideScalar(radius).clampLength(0,1);
    knob.style.transform = 'translate(' + steering.x*radius + 'px,' + steering.y*radius + 'px)';
    if (steering.length()<.12) steering.set(0,0);
  }
  stick.addEventListener('pointerdown',event => {
    if(stickId!==null||(overview&&!(studioOn&&(!playing||rec||movement)))||reelBusy)return;
    stickId = event.pointerId;
    stick.setPointerCapture(stickId);
    steer(event);
  });
  stick.addEventListener('pointermove',steer);
  for (const type of ['pointerup','pointercancel','lostpointercapture']) {
    stick.addEventListener(type,event => {
      if (event.pointerId===stickId) releaseStick();
    });
  }
  const settings = document.querySelector('#settings');
  const blind=$('viewBlind'),handle=$('blindHandle');
  let dragBlind=null;
  function openBlind(open){
    blind.classList.toggle('open',open);
    $('blindContent').inert=!open;
    handle.setAttribute('aria-expanded',String(open));
    handle.setAttribute('aria-label',open?'收起視角選單':'展開視角選單');
  }
  handle.onpointerdown=e=>{
    if(e.button!==0)return;
    handle.setPointerCapture(e.pointerId);
    dragBlind={id:e.pointerId,y:e.clientY,open:blind.classList.contains('open')};
  };
  handle.onpointermove=e=>{
    if(e.pointerId!==dragBlind?.id)return;
    const h=blind.offsetHeight;
    blind.style.transition='none';
    blind.style.transform='translateY('+T.MathUtils.clamp((dragBlind.open?0:-h)+e.clientY-dragBlind.y,-h,0)+'px)';
  };
  handle.onpointerup=handle.onpointercancel=e=>{
    if(e.pointerId!==dragBlind?.id)return;
    const dy=e.clientY-dragBlind.y;
    blind.style.transition=blind.style.transform='';
    openBlind(e.type==='pointercancel'?dragBlind.open:Math.abs(dy)>6?dy>0:!dragBlind.open);
    dragBlind=null;
  };
  handle.onclick=e=>{if(e.detail===0)openBlind(!blind.classList.contains('open'))};
  document.addEventListener('pointerdown',e=>{if(!blind.contains(e.target)&&blind.classList.contains('open'))openBlind(false)},true);
  $('blindContent').addEventListener('click',e=>{if(e.target.closest('button'))openBlind(false)});
  const details = document.querySelector('#details');
  const overheadButton = document.querySelector('#overhead');
  function showOptions(visible) {
    settings.setAttribute('aria-expanded',String(visible));
    document.body.toggleAttribute('data-options',visible);
  }
  settings.addEventListener('click',() => showOptions(!document.body.hasAttribute('data-options')));
  overheadButton.addEventListener('click',()=>choose(overview ? 'front' : 'overview'));
  document.querySelector('#entrance').addEventListener('click',()=>choose('front'));
  for (const button of document.querySelectorAll('nav [data-view]')) {
    if (['front','overview','edit'].includes(button.dataset.view)) continue;
    details.add(new Option(button.textContent,button.dataset.view));
  }
  details.addEventListener('change',()=>{ if (details.value) choose(details.value); });
  const inspection = document.querySelector('#inspect');
  const slowButton = document.querySelector('#slow');
  let inspectEnabled = false;
  let fullscreenOwned = false;
  let slowWalk = false;
  const setInspect = enabled => {
    inspectEnabled = enabled;
    document.body.toggleAttribute('data-inspecting',enabled);
    inspection.textContent = enabled ? '退出檢視' : '全螢幕檢視';
    inspection.setAttribute('aria-pressed',String(enabled));
  };
  async function toggleInspect() {
    if (inspectEnabled) {
      setInspect(false);
      if (document.fullscreenElement) await document.exitFullscreen().catch(() => {});
      return;
    }
    setInspect(true);
    if (document.fullscreenEnabled && !document.fullscreenElement) {
      try {
        await document.documentElement.requestFullscreen();
        fullscreenOwned = true;
      } catch {
        // Browsers that restrict fullscreen still show the expanded inspection layout.
      }
    }
  }
  inspection.addEventListener('click', toggleInspect);
  document.addEventListener('fullscreenchange', () => {
    if (!document.fullscreenElement && fullscreenOwned) {
      fullscreenOwned = false;
      setInspect(false);
    }
  });
  slowButton.addEventListener('click', () => {
    slowWalk = !slowWalk;
    slowButton.setAttribute('aria-pressed',String(slowWalk));
  });
  const updateLens = () => {
    camera.fov = camera.aspect < 1
      ? Math.min(112,T.MathUtils.radToDeg(2 * Math.atan(Math.tan(T.MathUtils.degToRad(standardFov / 2)) / camera.aspect)))
      : standardFov;
    camera.updateProjectionMatrix();
  };
  let filmSize=false;
  const resize = () => {
    camera.aspect = host.clientWidth / host.clientHeight;
    updateLens();
    if (overview) orbit();
    if(quickPlan){renderer.setPixelRatio(Math.min(devicePixelRatio,1.65));renderer.setSize(host.clientWidth,host.clientHeight,false)}else if(filmSize||mobile&&studioOn&&studio.classList.contains('large')){
      renderer.setPixelRatio(1);
      const surface=filmSize?screen:film;renderer.setSize(surface.width,surface.height,false);
    }else if(studioOn){
      renderer.setPixelRatio(cpu ? .78 : Math.max(1,Math.min(mobile?1.6:2.4,Math.max(1280/host.clientWidth,720/host.clientHeight))));
      renderer.setSize(host.clientWidth,host.clientHeight,false);
      gl.style.width='100%';gl.style.height='100%';
    }else{
      renderer.setPixelRatio(Math.min(devicePixelRatio, mobile ? 1.25 : 1.8));
      renderer.setSize(host.clientWidth,host.clientHeight);
    }
    dirty = true;
  };
  const choose = (id, spot) => {
    if(!studioOn&&(seatMotion||exchange||drinkTime||pressTime))return;
    if(!studioOn&&id!=='resumeActor'&&id!=='walk'&&visitor.seat){visitor.seat=null;visitor.sit=0;freeView=null}
    if(id==='edit'){
      for(const p of cast)if(p.seat){p.seat=null;p.sit=0;p.x=p.returnPoint.x;p.y=-p.returnPoint.z;placeActor(p)}
    }
    if(player&&!studioOn&&id!=="resumeActor")releasePlayer();
    if(camera.userData.focus&&!studioOn)changeFocus();showPhone(false);openBlind(false);
    keys.clear();
    releaseStick();
    showOptions(false);
    details.value = [...details.options].some(option=>option.value===id) ? id : '';
    finishEdit();
    if(id==='edit'||editing){worldBefore=null;worldPast.length=worldFuture.length=0}
    editing=id==='edit';
    document.body.toggleAttribute('data-editing',editing);
    indicator.visible=editing;
    plan = editing || id==='plan' || id==='doorplan';
    overview = id === 'overview' || plan;
    document.body.toggleAttribute('data-overview',overview);
    document.querySelector('.overview-help').textContent=plan ? '拖曳平移 · 撳通道地磚入舖' : '拖曳轉角度 · 撳通道地磚入舖';
    overheadButton.setAttribute('aria-pressed',String(overview));
    // Only the overhead pass cuts through the building. Never change the scene on elevation.
    overheadOnly = !overview ? [] : !plan ? cutaway : id!=='doorplan' ? planHidden :
      planHidden.filter(o=>!/^(Market passage quarry|Market passage floor|Raised guiding|Tactile paving|Worn corridor kickboard)/.test(o.name));
    document.querySelectorAll('[data-view]').forEach(btn =>
      btn.setAttribute('aria-pressed',String(btn.dataset.view === id)));
    if (overview) {
      setMouseFollow(false);
      if (document.pointerLockElement === gl) document.exitPointerLock();
      caption.textContent = plan ? '平面圖' : '全舖俯視';
      center.copy(plan ? pos(0,3.055,0) : pos(0,3.21,1.47));
      if(editing){drawLayout();if(!loaded)notice.textContent='連結資料有誤，已顯示原位'}
      azimuth=plan ? 0 : .37;
      elevation=plan ? Math.PI/2-.00001 : .90;
      span=plan ? 1 : 8.1;
      if(id==='doorplan'){
        caption.textContent='門口俯視';
        center.copy(pos(camera.aspect<1 ? 1.115 : .412,1.082,0));
        span=Math.max(camera.aspect<1?2.27:3.68,3.22*camera.aspect)/Math.max(4.96,7.55*camera.aspect);
      }
      orbit();
      return;
    }
    const [p,t,label,fov = 62] = spot ?? movedView(id);
    standardFov = fov;
    updateLens();
    camera.position.copy(p);
    camera.lookAt(t);
    caption.textContent = label;
    dirty = true;
  };
  document.querySelectorAll('[data-view]').forEach(b => b.addEventListener('click', () => choose(b.dataset.view)));
  const adjustLens = amount => {
    if (overview) {
      span = plan ? T.MathUtils.clamp(span + amount*Math.max(.002,span*.011),.095,1.6) : T.MathUtils.clamp(span + amount*.12,2.2,10.5);
      orbit();
      return;
    }
    standardFov = T.MathUtils.clamp(standardFov + amount,10,98);
    updateLens();
    dirty = true;
  };
  document.querySelectorAll('[data-zoom]').forEach(button =>
    button.addEventListener('click', () => adjustLens(Number(button.dataset.zoom))));
  const arrows = {ArrowUp:'w', ArrowDown:'s', ArrowLeft:'a', ArrowRight:'d'};
  const heldKeys = new Set(['w','a','s','d','q','e','c','shift']);
  window.addEventListener('focusin',e=>{
    if(e.target.matches('input:not([type=range]),textarea,[contenteditable=true]')){keys.clear();stopChase()}
  });
  let chase=false,mouseX=null;
  function stopChase(){
    if(!chase)return;
    chase=false;previewControl?.drag(false);delete document.body.dataset.chase;dirty=true;
  }
  function followX(){
    if(!chase||mouseX===null)return;
    if(!studioOn||quickPlan||rec||movement||live||countdown||reelBusy&&!previewControl){stopChase();return}
    const r=(previewControl?clipScrub:rail).getBoundingClientRect();
    if(!r.width)return;
    const f=T.MathUtils.clamp((mouseX-r.left)/r.width,0,1);
    if(previewControl){clipScrub.value=f*clipScrub.max;previewControl.seek(+clipScrub.value)}
    else seekTo(f);
  }
  window.addEventListener('pointermove',e=>{
    if(e.pointerType==='touch')return;
    mouseX=e.clientX;
    if(chase){followX();e.stopImmediatePropagation()}
  },true);
  window.addEventListener('pointerdown',e=>{mouseX=e.clientX},true);
  window.addEventListener('keyup',e=>{if(e.code==='KeyC'||e.key.toLowerCase()==='c')stopChase()},true);
  window.addEventListener('blur',()=>{stopChase();mouseX=null});
  window.addEventListener('keydown', event => {
    if($('exportBox').open||$('motionBox').open||$('takeDialog').open)return;
    const loadChord=event.altKey&&(event.code==='KeyS'||event.key.toLowerCase()==='s');
    if(studioOn&&!event.isComposing&&!event.shiftKey&&(!event.altKey||loadChord)&&(event.metaKey||event.ctrlKey)&&
       !home.open&&!shelf.open&&!$('library').open){
      const cmd=loadChord?'l':event.key.toLowerCase();
      if(['s','l','p'].includes(cmd)){
        event.preventDefault();
        if(event.repeat)return;
        document.activeElement?.blur();
        if(cmd==='s')saveProject(true);
        else if(cmd==='l')$('loadProject').click();
        else toggleActorLock();
        return;
      }
    }
    if(event.target?.closest?.('input:not([type=range]):not([type=button]):not([type=checkbox]),textarea,[contenteditable=true]')){
      if(!event.isComposing&&event.key==='Enter'&&event.target.type==='number')event.target.blur();
      return;
    }
    const isC=event.code==='KeyC'||event.key.toLowerCase()==='c';
    const editable=event.target?.closest?.('input:not([type=range]),textarea,[contenteditable=true]');
    const gameKey=!editable&&!event.isComposing&&!event.shiftKey&&!event.ctrlKey&&!$('takeDialog').open&&!shelf.open&&!$('library').open;
    if(studioOn&&!quickPlan&&!reelBusy&&!home.open&&!event.metaKey&&!event.ctrlKey&&!event.altKey){
      if(event.key.toLowerCase()==='p'||chosenLight&&event.key==='Escape'){
        event.preventDefault();
        if(!event.repeat){if(chosenLight)closeLights();else {const c=cueAt(lightClips,positionTime());if(c)selectLight(c);else addLight()}}
        return;
      }
      if(chosenLight&&['Delete','Backspace'].includes(event.key)){event.preventDefault();if(!event.repeat)removeLight();return}
    }
    if(gameKey&&isC&&event.metaKey&&event.altKey&&(studioOn||home.open||!overview)){
      event.preventDefault();stopChase();
      if(!event.repeat){
        if(home.open){home.close();if(studioOn)toggleCam(false)}
        else if(reelBusy){leaveAfterReel=true;stopReel()}
        else if(studioOn)toggleCam(false);
        else {showPhone(false);openHome()}
      }
      return;
    }
    if(gameKey&&studioOn&&!home.open&&!quickPlan&&!event.metaKey){
      const letter=event.code?.startsWith('Key')?event.code.slice(3).toLowerCase():event.key.toLowerCase();
      const rangeKey=event.altKey?({z:'a',c:'b',x:'clear'})[letter]:({i:'a',o:'b',x:'clear'})[letter];
      if(rangeKey){
        event.preventDefault();
        if(!event.repeat&&!playing&&!countdown&&!reelBusy){
          if(rangeKey==='clear')$('clearRange').click();else mark(rangeKey,positionTime());
          saveProject();
        }
        return;
      }
      if(isC&&!event.altKey){
        event.preventDefault();
        if(!event.repeat&&!editPointers.size&&!rec&&!movement&&!live&&!countdown&&(!reelBusy||previewControl)){
          chase=true;swivel=null;camDrag=null;document.body.dataset.chase='';
          previewControl?.drag(true);followX();
        }
        return;
      }
    }
    if($('reelHome').open||shelf.open||$('library').open||$('takeDialog').open)return;
    if(studioOn&&!quickPlan&&!event.altKey&&!event.shiftKey&&(event.metaKey||event.ctrlKey)&&
       !event.isComposing&&(event.code==='KeyA'||event.key.toLowerCase()==='a')&&!event.target?.closest?.('select')){
      event.preventDefault();
      if(event.repeat||playing||countdown||reelBusy||rec||movement||cameraBlocked())return;
      if(!frames.length){notifyShot('未有鏡頭關鍵幀');return}
      const head=positionTime()/timeline();
      if(chosenLight)closeLights();
      if(selectedEvent||staged)arm(null);
      focusSelection.clear();groupReset();frames.forEach(f=>keyGroup.add(f));
      if(!frames[activeKey])activeKey=0;
      keyAnchor=frames[activeKey];syncFrame();seekTo(head);
      notifyShot('已選 '+frames.length+' 粒關鍵幀');return;
    }
    if(!quickPlan&&!event.altKey&&!event.shiftKey&&(event.metaKey||event.ctrlKey)&&!event.isComposing&&
       (event.code==='KeyE'||event.key.toLowerCase()==='e')&&(!overview||studioOn)){
      event.preventDefault();
      if(event.repeat||(studioOn?!actorTake():!player))return;
      const id=(studioOn?studioActions():actionsHere())[1];
      if(!id)notifyShot('附近未有第二個互動');
      else if(studioOn)studioAction(id);
      else {showPhone(false);interact(id)}
      return;
    }
    if((studioOn||player)&&!quickPlan&&!event.altKey&&!event.ctrlKey&&!event.metaKey&&!event.isComposing&&(event.code==='KeyE'||event.key.toLowerCase()==='e')&&(!overview||studioOn)){
      event.preventDefault();
      if(studioOn)actKey(event);
      else if(!event.repeat){showPhone(false);interact()}
      return;
    }
    if(studioOn&&!quickPlan&&!event.altKey&&!event.metaKey&&!event.ctrlKey&&event.key.toLowerCase()==='f'&&actorTake()?.value.carry){
      event.preventDefault();if(!event.repeat)studioAction('drink');return;
    }
    if(!studioOn&&!overview&&!player&&!event.ctrlKey&&!event.metaKey&&!event.altKey&&(!phone.hidden||!event.target?.matches?.('input,textarea,select,[contenteditable]'))){
      if(event.key.toLowerCase()==='p'||(!phone.hidden&&event.key==='Escape')){
        event.preventDefault();if(!event.repeat)showPhone(phone.hidden);return;
      }
    }
    if(studioOn&&!quickPlan&&!event.metaKey&&!event.shiftKey&&!event.isComposing&&
       event.ctrlKey!==event.altKey&&!event.target?.closest?.('select')){
      // Option can change the printed character (e.g. ⌥1 → ¡).
      const digit=/^(Digit|Numpad)[12]$/.test(event.code)?event.code.slice(-1):event.key;
      if(digit==='1'||digit==='2'){
        event.preventDefault();
        if(!event.repeat&&!rec&&!movement&&!live&&!countdown&&!reelBusy){
          const total=timeline(),end=digit==='2';
          seekTo(event.ctrlKey?Number(end):(end?(outTime??total):inTime)/total);
        }
        return;
      }
    }
    const one=event.key==='1'||event.code==='Digit1'||event.code==='Numpad1'||event.key==='!';
    const five=event.key==='5'||event.code==='Digit5'||event.code==='Numpad5'||event.key==='%';
    if(quickPlan){
      const k=event.key.toLowerCase();
      if((k==='delete'||k==='backspace')&&selected===tree){
        event.preventDefault();if(!event.repeat)$('quickDelete').click();return;
      }
      if(event.target===quickPick&&!['escape','c'].includes(k))return;
      event.preventDefault();
      if(k==='escape')dragItem?abortGrab():quickMode(false);
      else if(/^[wasd]$/.test(k)){keys.add(k);if(!event.repeat)panLayout(.025)}
      else if(k==='r'&&!event.repeat&&!dragItem)changeItem(0,0,event.shiftKey?-15:15);
      return;
    }
    if(studioOn&&!event.isComposing&&!event.altKey){
      const k=event.key.toLowerCase(),mod=event.ctrlKey||event.metaKey;
      const typing=event.target?.closest?.('textarea,input:not([type=number]):not([type=range]),[contenteditable=true]');
      if(mod&&k==='r'&&!event.shiftKey&&selectedEvent&&!playing&&!countdown&&!reelBusy){
        event.preventDefault();if(!event.repeat)toggleRate();return;
      }
      if(!event.shiftKey&&((mod&&k==='r')||(!mod&&k==='r'&&!typing))){
        event.preventDefault();
        if(!event.repeat&&!reelBusy&&!$('roll').disabled){
          document.activeElement?.blur();
          if(playing&&!movement&&!rec)stopShot();
          requestRecord();
        }
        return;
      }
      if(!event.shiftKey&&mod&&!typing&&!event.target?.matches?.('input[type=number],select')&&
         (k==='['||k===']'||event.code==='BracketLeft'||event.code==='BracketRight')){
        event.preventDefault();
        if(event.repeat||playing||reelBusy||countdown||rec||movement)return;
        const left=k==='['||event.code==='BracketLeft';
        if(left&&!chosenLight&&(!selectedEvent||rateOpen))toggleRateKey();
        else trimToHead(left);
        return;
      }
      if(!mod&&k==='t'&&!typing&&!countdown){
        event.preventDefault();if(!event.repeat)toggleRate();return;
      }
      if(countdown&&k==='escape'){event.preventDefault();cancelCount();return}
      if(countdown&&!/^(w|a|s|d|e|q|shift|f)$/.test(k)&&!(armed&&(one||five||/^[0-4]$/.test(k)))){if(!mod)event.preventDefault();return}
      if(!mod&&!event.target?.matches?.('textarea,input:not([type=range]):not([type=number]),[contenteditable],#reelDock select')){
        if(!actorLock&&(armed||rec&&!blocked($('filmActor').value))&&(one||five||/^[0-4]$/.test(k))){
          event.preventDefault();
          if(!event.repeat){
            const menu=armed?$('actPose'):$('filmPose');
            if(k==='4'&&menu.querySelector('option[value="4"]').disabled)return;
            const old=+menu.value;
            if(old)menu.dataset.last=old;
            menu.value=one||five?gesture(old,event.shiftKey,one):k==='0'&&!old?(menu.dataset.last||0):+k;
            menu.onchange();
          }
          return;
        }
        if(!mod&&/^[io]$/.test(k)){
          event.preventDefault();if(!playing&&!reelBusy&&!event.repeat)mark(k==='i'?'a':'b',positionTime());return
        }
        if(/^[eqwasd]$/.test(k)&&event.target?.type==='number'){
          event.target.blur();event.preventDefault();
          if(!reelBusy&&(!playing||live||rec||movement))keys.add(k);
          return;
        }
      }
    }
    if(studioOn&&!quickPlan&&!home.open&&!shelf.open&&!$('library').open&&!event.isComposing&&
       !event.ctrlKey&&!event.metaKey&&!event.altKey&&!event.shiftKey){
      const key=event.key.toLowerCase();
      if(['j','k','l',' '].includes(key)||event.code==='Space'){
        event.preventDefault();
        if(event.repeat||rec||movement||countdown)return;
        const sign=key==='j'?-1:key==='l'?1:0;
        if(previewControl)previewControl.shuttle(sign);
        else if(!reelBusy)shuttle(sign);
        return;
      }
    }
    if(!$('reelDock').hidden){
      if(previewControl){
        if(event.code==='Space'||event.key===' '){event.preventDefault();if(!event.repeat)previewControl.toggle();return}
        if(event.key==='ArrowLeft'||event.key==='ArrowRight'){
          event.preventDefault();previewControl.step((event.key==='ArrowRight'?1:-1)/30);return;
        }
      }
      if(event.target?.closest?.('#reelDock input:not(#clipSeek),#reelDock select'))return;
      if(event.key==='Escape'){event.preventDefault();if(reelBusy)stopReel();else dock(false);return}
      if(reelBusy){if(event.code==='Space'){event.preventDefault();stopReel()}return}
      if(!event.ctrlKey&&!event.metaKey&&!event.altKey&&!event.target?.matches?.('input:not([type=range])')&&/^[io]$/i.test(event.key)){
        event.preventDefault();$(event.key.toLowerCase()==='i'?'rMarkIn':'rMarkOut').click();return;
      }
    }
    if(studioOn && !live && !event.altKey && !event.shiftKey && !event.isComposing){
      const mod=event.ctrlKey||event.metaKey, key=event.key.toLowerCase();
      const action=mod ? ({c:'copyKey',v:'pasteKey'})[key] :
        (key==='delete'||key==='backspace')?'removeKey':null;
      if(action==='removeKey'&&focusSelection.size){
        event.preventDefault();
        if(!event.repeat&&!playing&&!cameraBlocked()&&!countdown&&!reelBusy){
          checkpoint();focusKeys=focusKeys.filter(k=>!focusSelection.has(k));focusSelection.clear();
          focusControls(positionTime(),timeline());dirty=true;saveProject();checkpoint();
        }
        return;
      }
      if(action){
        if(event.target?.isContentEditable||event.target?.closest?.('textarea,input:not([type=range])')||!mod&&event.target?.matches?.('select'))return;
        if(mod&&key==='c'&&window.getSelection()?.toString())return;
        event.preventDefault();
        if(!event.repeat&&!rec&&!live&&!playing){if(action==='removeKey'){if(noCameraSelection&&!selectedEvent)return;if(selectedEvent&&rateOpen)removeRatePoint();else if(selectedEvent)deleteClip(selectedEvent);else deleteFrame(activeKey)}else $(action).click()}
        return;
      }
    }
    if(studioOn&&!event.metaKey&&!event.ctrlKey&&!event.altKey&&!live){
      const navKey={ArrowLeft:'prevFrame',ArrowRight:'nextFrame',ArrowUp:'prevKey',ArrowDown:'nextKey'}[event.key];
      if(navKey){
        if(event.target?.type==='number')event.target.blur();
        event.preventDefault();if(!rec&&!movement&&!reelBusy&&!countdown)$(navKey).click();return;
      }
    }
    if(event.key==='Escape'&&blind.classList.contains('open')){event.preventDefault();openBlind(false);handle.focus();return}
    if(studioOn&&!event.ctrlKey&&!event.metaKey&&!event.altKey){
      const action={'[':'prevKey',']':'nextKey','=':'addKey','+':'addKey','-':'removeKey'}[event.key];
      if(action){
        if(event.target?.type==='number'&&event.key==='-')return;
        event.preventDefault();
        if(!event.repeat&&!rec&&!live){
          if(event.target?.type==='number')event.target.blur();
          if(playing)seekTo(playFraction());
          $(action).click();
        }
        return;
      }
    }
    if(studioOn && (event.key===' '||event.code==='Space')&&!event.ctrlKey&&!event.metaKey&&!event.altKey){
      event.preventDefault();
      if(!event.repeat&&!rec)$('rehearse').click();
      return;
    }
    if(studioOn&&event.key==='Escape'){
      event.preventDefault();if(!event.repeat)toggleCam(false);return;
    }
    if($('library').open || (event.target?.tagName==='INPUT'&&!(studioOn&&event.target.type==='range'&&/^[wasdqe]$/i.test(event.key))))return;
    const k = arrows[event.key] ?? event.key.toLowerCase();
    if(editing&&!event.isComposing&&!event.ctrlKey&&!event.altKey&&!event.metaKey&&
       !event.target?.matches?.('input,textarea,[contenteditable]')&&/^[wasd]$/.test(event.key.toLowerCase())){
      event.preventDefault();
      if(!keys.has(k)){keys.add(k);panLayout(.025)}
      return;
    }
    if(editing&&event.target?.tagName!=='INPUT'){
      if((event.ctrlKey||event.metaKey)&&k==='z'){
        event.preventDefault();if(event.shiftKey)playback(redo,undo);else playback(undo,redo);return;
      }
      if(arrows[event.key]||k==='r'){
        event.preventDefault();
        changeItem(Number(k==='d')-Number(k==='a'),Number(k==='w')-Number(k==='s'),k==='r'?(event.shiftKey?5:-5):0);
        return;
      }
    }
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    if(!phone.hidden&&event.target?.closest?.('#handset input,#handset select'))return;
    if(!studioOn&&!overview&&!event.isComposing&&!event.target?.matches?.('select,textarea,[contenteditable=true]')){
      if(k==='q'){event.preventDefault();if(!event.repeat)cycle(event.shiftKey?-1:1);return}
      if(one||five||/^[0-4]$/.test(k)){event.preventDefault();if(!event.repeat)strike(one?1:five?5:Number(k),event.shiftKey);return}

    }
    if(!studioOn&&!overview&&k==='f'&&(holder===subject()||exchange)){
      event.preventDefault();if(!event.repeat)drink();return;
    }
    if(k==='f'&&(studioOn||(!overview&&!player))){
      event.preventDefault();if(!event.repeat){showPhone(false);changeFocus()}return;
    }
    if(k===' '&&!overview&&player&&!event.repeat){event.preventDefault();callLift();return}
    if(studioOn&&['m','f'].includes(k))return;
    if (k === 'm' && !event.repeat) choose(overview ? 'front' : 'overview');
    if (k === 'f' && !event.repeat) {
      event.preventDefault();
      void toggleInspect();
    }
    if(k==='escape'&&!overview&&!studioOn&&!event.repeat){
      event.preventDefault();
      if(document.pointerLockElement===gl)document.exitPointerLock();
      else if(!document.fullscreenElement)setMouseFollow(!mouseFollow,true);
      return;
    }
    if(k==='escape'&&inspectEnabled&&!document.fullscreenElement)setInspect(false);
    if (k === '=' || k === '+' || k === '-') {
      event.preventDefault();
      adjustLens(k === '-' ? 4 : -4);
    }
    if (!heldKeys.has(k)||k==='c'&&(studioOn||player)) return;
    event.preventDefault();
    if (!overview || (studioOn&&(!playing||rec||movement))) {
      const first=!keys.has(k);
      keys.add(k);
      if(first&&studioOn&&(!playing||rec&&!live)&&k!=='shift')flyKey(.025);
    }
  });
  window.addEventListener('keyup',event=>{
    const k=arrows[event.key]??event.key.toLowerCase();
    keys.delete(k);
  });
  window.addEventListener('blur', () => {
    keys.clear();
    releaseStick();setMouseFollow(false);
    finishEdit();pointers.clear();
  });
  const turn = (dx,dy) => {
    if(livePause)return;
    if (overview) {
      if (plan) {
        const scale = (overhead.right-overhead.left)/host.clientWidth;
        center.x=T.MathUtils.clamp(center.x-dx*scale,editing||quickPlan?-11.91:-2.6,editing||quickPlan?6.6:2.6);
        center.z=T.MathUtils.clamp(center.z-dy*scale,-7.45,studioOn?7.5:editing?3.1:1.2);
        orbit();
        return;
      }
      azimuth = T.MathUtils.clamp(azimuth - dx*.005,.09,1.22);
      elevation = T.MathUtils.clamp(elevation + dy*.005,.60,1.54);
      orbit();
      return;
    }
    const sensitivity = mobile ? .005 : .003;
    camera.rotation.y -= dx*sensitivity;
    camera.rotation.x = T.MathUtils.clamp(camera.rotation.x-dy*sensitivity,-1.5707,1.5707);
    dirty = true;
  };
  // Escape is reserved by browsers for native pointer lock. This mode also
  // works when the page is embedded or pointer lock cannot be requested.
  let mouseFollow=false;
  let player=null,freeView=null,stride=0,gait=0;
  function setMouseFollow(enabled,announce=false){
    mouseFollow=enabled;
    document.body.toggleAttribute('data-follow',enabled);
    walkHelp(enabled,!!player);
    if(announce){
      pointers.clear();
      notifyShot(enabled?'滑鼠跟隨 · Esc 切換左鍵拖曳':'按住左鍵拖曳轉頭 · Esc 切換滑鼠跟隨');
    }
  }
  function walkHelp(enabled,actor){
    document.querySelector('.instructions').textContent=
      (enabled?'滑鼠轉頭 · Esc 切換左鍵拖曳':'左鍵拖曳轉頭 · Esc 切換滑鼠跟隨')+' · WASD 行走 · Shift 快行 · Q 換人 · Shift+Q 上一位 · '+(actor?'1–5 姿勢 · 0 開關 · E 互動':'E 升高 · C 降低')+' · ⌘⌥C 攝影機';
  }
  setMouseFollow(false);
  lock.hidden = !gl.requestPointerLock;
  lock.addEventListener('click', () => {
    if (document.pointerLockElement === gl) document.exitPointerLock();
    else gl.requestPointerLock()?.catch(() => caption.textContent='拖曳畫面轉頭');
  });
  document.addEventListener('pointerlockchange', () => {
    const locked = document.pointerLockElement === gl;
    setMouseFollow(false);
    document.body.toggleAttribute('data-locked',locked);
    keys.clear();
  });
  document.addEventListener('mousemove', event => {
    if (document.pointerLockElement === gl) turn(event.movementX,event.movementY);
  });
  const ray = new T.Raycaster();
  const ground = new T.Plane(new T.Vector3(0,1,0),0);
  const point = new T.Vector3();
  function floorAt(event) {
    const rect = gl.getBoundingClientRect();
    ray.setFromCamera(new T.Vector2(2*(event.clientX-rect.left)/rect.width-1,
      1-2*(event.clientY-rect.top)/rect.height),overhead);
    return ray.ray.intersectPlane(ground,point) && Math.abs(point.x)<=1.9 && point.z<=.25 &&
        canWalk(point.x,point.z);
  }
  function visitFloor(event) {
    if (!floorAt(event)) {
      caption.textContent = '揀通道上嘅地磚';
      return;
    }
    point.y = 1.57;
    const target = point.clone().add(new T.Vector3(0,-.10,point.z < -3.5 ? 1 : -1));
    choose('walk',[point,target,'舖內',58]);
  }
  const pointers = new Map();
  const spread = () => {
    const [a,b]=pointers.values();
    return Math.hypot(a.x-b.x,a.y-b.y);
  };
  // Safari can start a page pan or native pinch during a captured pointer gesture.
  const preventScroll = event => {
    if (event.cancelable) event.preventDefault();
  };
  for (const type of ['touchmove', 'gesturestart', 'gesturechange']) {
    host.addEventListener(type, preventScroll, {passive:false});
  }
  gl.addEventListener('wheel', event => {
    preventScroll(event);
    if(!quickPlan&&event.shiftKey&&event.metaKey&&(!overview&&!player||studioOn)){event.preventDefault();changeAperture(event);return}
    if(event.shiftKey&&!overview&&!player&&!studioOn){changeFocus(event.deltaY||event.deltaX);return}
    if (mobile || pointers.size || document.pointerLockElement === gl ||
        event.ctrlKey || event.metaKey || Math.abs(event.deltaX) > Math.abs(event.deltaY)) return;
    adjustLens(Math.sign(event.deltaY) * (event.deltaMode === 0 ? 2.6 : 4));
  }, {passive:false});
  gl.addEventListener('pointerdown', event => {
    if (event.button !== 0 || pointers.size>=2 || document.pointerLockElement === gl) return;
    showOptions(false);
    pointers.set(event.pointerId,{x:event.clientX,y:event.clientY,travel:0});
    if (pointers.size===2&&dragItem)abortGrab();
    if (pointers.size===2) pointers.forEach(p=>p.travel=Infinity);
    gl.setPointerCapture(event.pointerId);
    if(studioPointer(event,true))return;
    if(editing||quickPlan)startEdit(event);
  });
  gl.addEventListener('pointermove', event => {
    const drag=pointers.get(event.pointerId);
    if (!drag) {
      if(mouseFollow&&phone.hidden&&!overview&&!studioOn&&!document.pointerLockElement&&event.pointerType==='mouse'&&event.buttons===0)
        turn(event.movementX,event.movementY);
      if(editing){
        const [x,y]=editorPoint(event),w=items.find(p=>p.wall&&distanceTo(p,x,y)<.068);
        gl.style.cursor=w?'pointer':'grab';
        if(w)notice.textContent=w.name+' · 撳一下編輯';else if(notice.textContent.endsWith('撳一下編輯'))notice.textContent=wallsOnly?'揀牆身移位':'拖物件執位 · WASD 平移圖則';
        return;
      }
      if (overview && !studioOn && event.pointerType==='mouse') gl.style.cursor = floorAt(event) ? 'pointer' : 'grab';
      return;
    }
    const distance=pointers.size===2 ? spread() : 0;
    const dx=event.clientX-drag.x, dy=event.clientY-drag.y;
    drag.travel += Math.hypot(dx,dy);
    drag.x=event.clientX;
    drag.y=event.clientY;
    if(studioPointer(event,false))return;
    if((editing||quickPlan)&&dragItem&&dragItem.id===event.pointerId&&pointers.size===1){
      if(drag.travel>3)moveEdit(event);
      return;
    }
    if (distance>0) adjustLens((distance-spread())*.18);
    else if (drag.travel>4) turn(dx,dy);
  });
  gl.addEventListener('pointerup', event => {
    if(editing||quickPlan)finishEdit();
    else if(studioOn&&overview)camDrag=null;
    else if(!overview&&(pointers.get(event.pointerId)?.travel<=4||document.pointerLockElement===gl))tapDoor(event);
    else if (overview && pointers.get(event.pointerId)?.travel<=4) visitFloor(event);
  });
  for (const type of ['pointerup','pointercancel','lostpointercapture']) {
    gl.addEventListener(type, event => {if(dragItem?.id===event.pointerId){if(type==="pointercancel")abortGrab();else finishEdit()}pointers.delete(event.pointerId)});
  }
  document.querySelectorAll('[data-key]').forEach(b => {
    b.addEventListener('pointerdown', event => {
      b.setPointerCapture(event.pointerId);
      keys.add(b.dataset.key);
    });
    for (const type of ['pointerup','pointercancel','lostpointercapture'])
      b.addEventListener(type, () => keys.delete(b.dataset.key));
    b.addEventListener('click', event => {
      if (event.detail !== 0 || !['q','e','c'].includes(b.dataset.key)) return;
      camera.position.y = T.MathUtils.clamp(camera.position.y+(b.dataset.key === 'e' ? .15 : -.15),.055+streetLevel(camera.position.z,camera.position.x),12);
      dirty = true;
    });
  });

  const liftAction=$('liftAction');
  const sliding=[],swinging=[];
  for(const o of geometry.children){
    if(/^Market lift · (leaf|seal) /.test(o.name))sliding.push({o,z:o.position.z,s:o.name.includes('-1')?-1:1});
    if(o.name.startsWith('Market west leaf ')){
      const s=o.name.includes('leaf -1')?-1:1;
      swinging.push({o,s,x:o.position.x,z:o.position.z,q:o.quaternion.clone()});
    }
  }
  const outerPanel=new T.Vector3(4.68+liftSetback,1.173,2.34),innerPanel=new T.Vector3(5.10+liftSetback,1.08,1.125);
  const liftKeys=geometry.children.filter(o=>/^Market lift · (push button|call light|chevron|inner open)/.test(o.name)).map(obj=>{
    const mats=[];
    obj.traverse(m=>{if(m.isMesh){m.material=m.material.clone();mats.push([m.material,m.material.emissive.clone(),m.material.emissiveIntensity])}});
    return {obj,x:obj.position.x,inner:obj.name.includes('inner'),mats};
  });
  const liftTarget=()=>camera.position.x>5.08+liftSetback?innerPanel:outerPanel;
  function nearLift(){
    return !!player&&!overview&&!studioOn&&near(liftTarget(),1.6);
  }
  let approach=null,pressedInside=false;
  function callLift(){
    if(!nearLift()||pressTime||seatMotion||exchange||drinkTime)return;
    pressTime=.001;pressOwner=player;pressedInside=liftTarget()===innerPanel;
    if(player){
      const p=player,t=liftTarget();p.panel=t.clone();
      pressedInside=t===innerPanel;
      const start=camera.position.clone(),goal=t.clone();goal.y=start.y;
      const dir=start.clone().sub(goal);
      if(dir.length()>.53){
        dir.x=(pressedInside?1:-1)*Math.max(.24,Math.abs(dir.x));
        const end=goal.clone().add(dir.setLength(.49));
        if(pressedInside)end.x=Math.max(end.x,5.35+liftSetback);
        else end.x=Math.min(end.x,4.45+liftSetback);
        const path=[];
        if(pressedInside&&start.x<5.28+liftSetback)path.push(new T.Vector3(5.3+liftSetback,start.y,1.745));
        if(!pressedInside&&start.x>4.51+liftSetback)path.push(new T.Vector3(4.46+liftSetback,start.y,1.745));
        path.push(end);
        if(path.every(v=>canWalk(v.x,v.z)))approach=path;
      }
      gait=0;keys.clear();releaseStick();
      p.r=(Math.round(T.MathUtils.radToDeg(Math.atan2(t.x-p.x,t.z+p.y)))+360)%360;
      if(p.pose)p.lastPose=p.pose;p.pose=0;playerUI();
    }
    dirty=true;
  }
  function liftFeedback(dt){
    if(!pressTime)return;
    if(pressOwner&&approach){
      const p=pressOwner,d=approach[0].clone().sub(camera.position),length=d.length();
      d.setLength(Math.min(length,dt*1.15));
      camera.position.add(d);p.x=camera.position.x;p.y=-camera.position.z;
      stride=(stride+d.length()/.92)%1;
      p.r=T.MathUtils.radToDeg(Math.atan2(p.panel.x-p.x,p.panel.z+p.y));
      if(length<=dt*1.15){approach.shift();if(!approach.length)approach=null}
      placeActor(p,stride,Math.min(1,6*length));dirty=true;return;
    }
    const before=pressTime;pressTime+=dt;
    const t=pressTime;
    if(before<.3&&t>=.3)doors.hold=8;
    if(pressOwner){
      pressOwner.press=T.MathUtils.smoothstep(t,0,.3)*(1-T.MathUtils.smoothstep(t,.39,.66));
      placeActor(pressOwner);
    }
    if(t>=.66){pressOwner=null;pressTime=0}
    dirty=true;
  }
  function panelLight(){
    const down=T.MathUtils.smoothstep(pressTime,.21,.31)*(1-T.MathUtils.smoothstep(pressTime,.39,.51));
    for(const {obj,x,inner,mats} of liftKeys){
      obj.position.x=x+(inner===pressedInside?(inner?-1:1)*.006*down:0);
      const lit=doors.hold>0||down>.1;
      for(const [m,e,intensity] of mats){
        if(lit){m.emissive.setHex(0xffad35);m.emissiveIntensity=1.8}
        else{m.emissive.copy(e);m.emissiveIntensity=intensity}
      }
    }
  }
  liftAction.onclick=callLift;
  function tapDoor(e){
    if(!player||overview||studioOn||seatMotion||exchange||drinkTime||pressTime)return;
    const r=gl.getBoundingClientRect();
    ray.setFromCamera(document.pointerLockElement===gl?new T.Vector2():new T.Vector2((e.clientX-r.left)/r.width*2-1,1-(e.clientY-r.top)/r.height*2),walkCamera());
    const hit=ray.intersectObjects([geometry,waterRoot].filter(o=>o.visible),true).find(h=>{
      for(let o=h.object;o;o=o.parent)if(!o.visible)return false;
      return true;
    });
    if(!hit)return;
    const obj=hit.object.parent,n=obj.name;
    if(/^Market lift · (call|push|chevron|inner|speaker|display)/.test(n)){
      if(nearLift())callLift();else notifyShot('行近𨋢掣再撳 E');
      return;
    }
    if(subject().seat){if(['chair','stool'].includes(obj.userData.layout)||/tread/i.test(n))interact('stand');return}
    if(/tread/i.test(n)&&canSit('ledge')){sitDown('ledge');return}
    if((obj.parent===waterRoot||waterParts.some(v=>v.obj===obj))&&!holder)moveWater();
    else if(['chair','stool'].includes(obj.userData.layout)&&canSit(obj.userData.layout))sitDown(obj.userData.layout);
  }
  function stepDoors(dt){
    liftFeedback(dt);panelLight();
    const {x,z}=camera.position;
    const inside=x>5.08+liftSetback,near=nearLift()&&!nearTree();
    liftAction.hidden=!near;
    const inGap=x>4.39+liftSetback&&x<5.47+liftSetback&&Math.abs(z-1.745)<.56;
    doors.hold=Math.max(0,doors.hold-dt);
    if(inGap&&doors.lift>.78)doors.hold=Math.max(doors.hold,2);
    const l=T.MathUtils.clamp(doors.lift+dt*(doors.hold>0?.91:-.72),0,1);
    if(l!==doors.lift){
      doors.lift=l;dirty=true;
      for(const {o,s,z} of sliding)o.position.z=z-s*.46*T.MathUtils.smoothstep(l,0,1);
    }
    if(near){
      const label=l===1?(inside?'𨋢門已開 · 行出去':'𨋢門已開 · 行入去'):doors.hold>0?'開門中…':actionLabel(actionsHere().indexOf('lift'),'lift')+(inside?'開門':'撳𨋢');
      if(liftAction.textContent!==label)liftAction.textContent=label;
    }
  }
  function gateBodies(skip=null){
    const bodies=[];
    if(!overview&&!player&&(!studioOn||live)&&skip!==camera&&Math.abs(camera.position.x-gate.x)<1.06)bodies.push(camera.position);
    for(const p of cast){
      if(p===skip||p.rig?.visual.visible===false)continue;
      const at=p.rig?.visual.position||{x:p.x,z:-p.y};
      if(Math.abs(at.x-gate.x)<1.06)bodies.push(at);
    }
    return bodies;
  }
  function pushStep(who,x,z,filming=false){
    if(!canWalk(x,z,filming,true))return false;
    if(Math.abs(x-gate.x)>1.06)return true;
    const bodies=gateBodies(who);
    bodies.push({x,z});
    return leaves.every(leaf=>hingeRange(leaf,bodies));
  }
  function updateGate(dt){
    if(!gateContact(gateBodies(),dt))return;
    for(const {o,s,x,z,q} of swinging){
      const a=leaves[s>0?1:0].angle*s,px=gate.x,pz=gate.z-s*gate.span;
      o.position.x=px+(x-px)*Math.cos(a)+(z-pz)*Math.sin(a);
      o.position.z=pz-(x-px)*Math.sin(a)+(z-pz)*Math.cos(a);
      o.quaternion.copy(q).premultiply(new T.Quaternion().setFromAxisAngle(new T.Vector3(0,1,0),a));
    }
    dirty=true;
  }

  // POC LENS BEGIN
// PostOfficeCam. Store the ratio name, never a device-dependent resolution.
const frameFormats = Object.freeze(['16:9','9:16','4:3','3:4','1:1','4:5','3:2','2:3','21:9','2.39:1']);
function safeAspect(value) {
  return frameFormats.includes(value) ? value : frameFormats[0];
}
function frameSize(value, maxWidth, maxHeight=maxWidth, even=true) {
  if (![maxWidth,maxHeight].every(n=>Number.isFinite(n)&&n>=2)) throw new RangeError('Invalid frame bounds');
  let [a,b] = safeAspect(value).split(':').map(Number);
  if (a===2.39) {a=239;b=100}
  if (a===21) {a=7;b=3}
  const ratio=a/b, k=Math.min(maxWidth/a,maxHeight/b);
  // Use exact even multiples for common formats. Approximate scope to the
  // nearest two pixels when the exact multiple would waste resolution.
  const scale=2*Math.floor(k/2);
  if (even && scale>0 && scale>=.94*k) return {width:a*scale,height:b*scale,ratio};
  const fit=(size,bound)=>even ? 2*Math.max(1,Math.min(Math.floor(bound/2),Math.round(size/2))) : size;
  return {width:fit(k*a,maxWidth),height:fit(k*b,maxHeight),ratio};
}
// Return a silent synchroniser for undo, shot preview, load and busy states.
function mountAspectRatio({select, change, value}) {
  const doc=select.ownerDocument;
  select.setAttribute('aria-label','畫幅比例');
  select.replaceChildren(...frameFormats.map(id=>{
    const option=doc.createElement('option');
    option.value=id; option.textContent=id;
    return option;
  }));
  const sync=(ratio,busy=false)=>{
    select.value=safeAspect(ratio);
    select.disabled=!!busy;
  };
  sync(value);
  select.onchange=()=>{if(!select.disabled) change(safeAspect(select.value))};
  return sync;
}

// PostOfficeCam. Y up, metres, seconds. Pan zero points toward -Z.
// Take a detached snapshot of the live player view, never a shot or draft.
function cameraOrigin(actor, view, {pan=0, tilt=-.12, height=1.4, range=4, radius=12}={}) {
  const {x,y,z}=actor;
  if (![x,y,z].every(Number.isFinite)) throw RangeError('Invalid player position');
  const usable=view && ['x','y','z','pan','tilt','mm'].every(k=>Number.isFinite(view[k])) &&
    view.mm>0 && Math.hypot(x-view.x,y-view.y,z-view.z)<=radius;
  const lens=usable ? {...view} : {
    x:x-range*Math.sin(pan)*Math.cos(tilt), y:y+height-range*Math.sin(tilt),
    z:z+range*Math.cos(pan)*Math.cos(tilt), pan, tilt, bank:0, mm:24, focus:range, f:2.8
  };
  return {actor:{...actor},camera:lens};
}

// Inputs are normalised right, forward and lift. Stop on release, even when
// a touch is cancelled. Keep the acceleration clock outside saved poses.
function aerialStep(pose, input, seconds, {speed=8, boost=2.5, bounds={}, floorAt}={}) {
  const {right=0,forward=0,lift=0,fast=false,held=0}=input;
  if (![right,forward,lift,seconds,held].every(Number.isFinite)) throw RangeError('Invalid flight input');
  const mag=Math.hypot(right,forward,lift);
  if (mag<.065 || seconds<=0) return {pose,held:0};
  const dt=Math.min(seconds,.1), age=Math.max(0,held);
  const ramp=t=>t-.22*(1-Math.exp(-t/.22));
  const step=(ramp(age+dt)-ramp(age))*speed*(fast?boost:1)/Math.max(1,mag);
  const c=Math.cos(pose.pan),s=Math.sin(pose.pan);
  function limit(k,value) {
    const [lo,hi]=bounds[k]||[-Infinity,Infinity];
    return Math.max(lo,Math.min(hi,value));
  }
  const x=limit('x',pose.x+step*(right*c+forward*s));
  const z=limit('z',pose.z+step*(right*s-forward*c));
  const y=limit('y',Math.max(pose.y+lift*step,floorAt?.(x,z)??-Infinity));
  return {pose:{...pose,x,y,z},held:age+dt};
}

// Session optics are deliberately independent from transforms and saved reels.
function cameraPreferences(lens,aspect,shutter=60,dof=false){
 const value=(x,fallback)=>Number.isFinite(x)&&x>0?x:fallback;
 return {mm:value(lens.mm,24),f:value(lens.f??lens.aperture,2.8),focus:value(lens.focus,0),aspect,shutter:value(shutter,60),dof:!!dof}
}
function eventCast(actors,chosen){
 return actors.length===1?actors[0]:actors.find(p=>String(p.id)===chosen)
}
function mountEventTracks({stage,actors,select,record,clips,changeShutter,events,assign,jump}){
 const el=id=>document.getElementById(id),trigger=el('pActor');
 const strip=document.createElement('div');
 strip.id='pEventTracks';strip.hidden=true;strip.className='pocBar';
 strip.innerHTML='<select id="pCast" aria-label="選擇角色"></select><button id="pPerson">人物軌</button><button id="pMachine">鏡頭軌</button><button id="pTake">● 錄製</button><button id="pClipsBtn">片段</button><button id="pHideTracks" aria-label="收起軌道選擇">×</button>';
 const lanes=document.createElement('div');lanes.id='pEventRows';lanes.hidden=true;
 stage.append(strip,lanes);
 const names=document.querySelectorAll('#pTracks .pNames span');
 for(const index of [0,2]){
  const label=names[index];label.role='button';label.tabIndex=0;
  label.onclick=()=>{
   if(state.busy||state.recording)return;
   if(!index){select(null);show(false);return}
   show();if(!human.disabled)human.click()
  };
  label.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();e.stopPropagation();label.click()}}
 }
 let rowKey='';
 function renderRows(people,frozen){
  const rows=events(),key=JSON.stringify([people.map(p=>p.id),rows,frozen]);
  if(rowKey===key)return;
  rowKey=key;lanes.replaceChildren();lanes.hidden=!rows.length||frozen;
  if(lanes.hidden)return;
  rows.forEach(({id,actor,start,end,total},i)=>{
   const line=document.createElement('div'),btn=document.createElement('button');
   btn.textContent='事件 '+(i+1)+'　'+start.toFixed(1)+' – '+end.toFixed(1)+' s';
   btn.style.setProperty('--from',100*start/total+'%');btn.style.setProperty('--to',100*end/total+'%');
   btn.onclick=()=>{selected=actor;jump(id);select(people.find(p=>p.id===actor))};line.append(btn);
   if(people.length>1&&assign){
    const role=document.createElement('select');role.setAttribute('aria-label','事件 '+(i+1)+' 角色');
    for(const p of people)role.add(new Option(p.name,p.id));role.value=actor;
    role.onchange=()=>{const who=role.value;role.value=actor;assign(id,who);sync()};line.append(role)
   }
   lanes.append(line)
  })
 }
 const choose=el('pCast'),human=el('pPerson'),machine=el('pMachine'),take=el('pTake'),edit=el('pClipsBtn'),close=el('pHideTracks');
 const shutter=document.createElement('select');shutter.id='pShutter';shutter.setAttribute('aria-label','快門');
 for(const n of [24,30,48,50,60,100,120,125,250,500,1000])shutter.add(new Option('快門 1/'+n,n));
 shutter.value='60';shutter.onchange=()=>changeShutter(+shutter.value);el('pLock').after(shutter);
 let state={},selected='',list='';
 function sync(next=state){
  state=next;
  const {active,busy,recording,locked,shutterSpeed}=state;
  if(shutterSpeed&&+shutter.value!==shutterSpeed)shutter.value=String(shutterSpeed);
  shutter.disabled=!!busy||!!recording;
  names[0].setAttribute('aria-pressed',String(active==null));names[2].setAttribute('aria-pressed',String(active!=null));
  if(strip.hidden)return;
  const people=actors(),sig=JSON.stringify(people.map(p=>[p.id,p.name]));
  renderRows(people,!!(busy||recording||locked));
  if(list!==sig){
   list=sig;choose.replaceChildren(new Option('揀角色',''));
   for(const p of people)choose.add(new Option(p.name,p.id));
   choose.hidden=people.length<2
  }
  if(active!=null)selected=String(active);
  const who=eventCast(people,selected);
  if(choose.value!==String(who?.id??''))choose.value=String(who?.id??'');
  const stop=!!recording;
  for(const b of [choose,edit,close,machine,human])b.disabled=!!busy||stop;
  human.disabled||=!who||!!locked;
  machine.disabled||=!who&&active==null;
  human.setAttribute('aria-pressed',String(active!=null));machine.setAttribute('aria-pressed',String(active==null));
  take.hidden=active==null&&!stop;take.disabled=!stop&&(!!busy||!!locked);
  const label=recording||'● 錄製';if(take.textContent!==label)take.textContent=label
 }
 function show(visible=true){strip.hidden=!visible;if(!visible){lanes.hidden=true;rowKey=''}trigger.setAttribute('aria-expanded',String(visible));sync()}
 trigger.onclick=()=>{
  if(state.recording)return record();
  if(state.busy)return;
  if(state.active!=null)select(null);
  selected='';show()
 };
 choose.onchange=()=>{selected=choose.value;if(state.active!=null)select(null);sync()};
 human.onclick=()=>{const p=eventCast(actors(),choose.value);if(p&&state.active!==p.id)select(p)};
 machine.onclick=()=>select(null);take.onclick=record;
 edit.onclick=()=>{show(false);clips()};close.onclick=()=>{if(state.active!=null)select(null);show(false)};
 for(const type of ['pointerdown','touchstart','wheel'])for(const panel of [strip,lanes])panel.addEventListener(type,e=>e.stopPropagation());
 return {sync,show}
}

// Resolve independently per actor. Sample the returned clip at clamped time.
function heldEvent(list,time,actor){
 let first,previous,earliest=Infinity,last=-Infinity;
 for(const clip of list){
  if(actor!=null&&clip.actor!==actor)continue;
  const start=clip.start??clip.at;
  if(start<earliest){earliest=start;first=clip}
  if(start<=time+1e-7&&start>last){last=start;previous=clip}
 }
 return previous??first
}
// One timeline may use seconds, another integer frames. Move a whole selection
// by one delta, comparing both edges to stationary marks in screen pixels.
function snapTime(raw,targets,unit,offsets=[0],fallback=raw){
 let best=8*unit,value=fallback;
 for(const offset of offsets)for(const target of targets){
  if(!Number.isFinite(target))continue;
  const distance=Math.abs(raw+offset-target);
  if(distance<=best){best=distance;value=target-offset}
 }
 return value
}

// Units are metres, radians and timeline seconds. Never write a rendered offset
// into a keyframe. The same timestamp gives the same pose during export.
function shotMotion(input={}){
 const n=(k,def,lo,hi)=>Number.isFinite(input[k])?Math.min(hi,Math.max(lo,input[k])):def;
 const target=input.target;
 return {target:target&&[target.x,target.y,target.z].every(Number.isFinite)?{x:target.x,y:target.y,z:target.z}:null,
  arc:n('arc',0,-360,360),bend:n('bend',0,-100,100),on:!!input.on,link:input.link!==false,
  speed:n('speed',1,.1,4),x:n('x',.25,0,2),y:n('y',.25,0,2)}
}
function moveShot(base,opts,time,total,keys=[]){
 const p={...base};
 if(!opts)return p;
 const rad=Math.PI/180,t=Math.max(0,Math.min(1,time/Math.max(total,1e-6)));
 if(opts.bend&&keys.length>1){
  const i=keys.findIndex(k=>k.at>time);
  if(i>0){
   const a=keys[i-1],b=keys[i],start=a.at+(a.wait||0);
   if(time>start&&b.at>start){
    const u=(time-start)/(b.at-start),s=u*u*(3-2*u);
    const h=4*s*(1-s)*opts.bend/100;
    p.x-=(b.z-a.z)*h;p.z+=(b.x-a.x)*h
   }
  }
 }
 if(opts.target){
  const c=opts.target,dx=p.x-c.x,dz=p.z-c.z;
  const a=opts.arc*rad*t,cs=Math.cos(a),sn=Math.sin(a);
  p.x=c.x+dx*cs+dz*sn;p.z=c.z+dz*cs-dx*sn;
  const r=Math.hypot(dx,dz);
  if(r>1e-6)p.pan=Math.atan2(c.x-p.x,p.z-c.z);
  if(r>1e-6||Math.abs(c.y-p.y)>1e-6)p.tilt=Math.atan2(c.y-p.y,r)
 }
 if(opts.on){
  const w=2*Math.PI*time*opts.speed;
  const noise=(w,phase)=>.52*Math.sin(.69*w+phase)+.29*Math.sin(1.63*w+2*phase)+.13*Math.sin(3.11*w)+.06*Math.sin(5.29*w+phase);
  p.pan+=noise(w,.3)*rad*opts.x;p.tilt+=noise(.93*w,2.1)*rad*opts.y
 }
 return p
}
function pickShotPoint(T,scene,cam,exclude){
 cam.updateMatrixWorld(true);
 const ray=new T.Raycaster(),meshes=[];
 ray.setFromCamera({x:0,y:0},cam);ray.near=.12;ray.far=Math.min(cam.far,400);
 scene.traverseVisible(m=>{if(m.isMesh&&m!==exclude&&!m.material?.transparent&&m.material?.visible!==false)meshes.push(m)});
 const hit=ray.intersectObjects(meshes,false)[0];
 return hit?{x:hit.point.x,y:hit.point.y,z:hit.point.z}:null
}
function mountShotMotion({read,write,pick,prepare,notify}){
 const el=id=>document.getElementById('p'+id),button=el('Drone'),panel=document.createElement('div');
 panel.id='pMotion';panel.hidden=true;panel.setAttribute('role','group');panel.setAttribute('aria-label','運鏡設定');
 panel.innerHTML='<div><strong>運鏡</strong><button id="pMotionReset">重設運鏡</button><button id="pMotionDone">完成</button></div><div><button id="pPick">鎖定畫面中心</button><button id="pUnlock">解除目標</button></div><small id="pMotionHint"></small>';
 function slider(key,label,min,max,step,suffix){
  const row=document.createElement('label');
  row.innerHTML='<span>'+label+'</span><input type="range" aria-label="'+label+'" id="pM'+key+'" min="'+min+'" max="'+max+'" step="'+step+'"><output></output>';
  const input=row.querySelector('input');input.dataset.suffix=suffix;
  input.oninput=()=>update(key,Number(input.value),drag!==key);
  input.onchange=input.onpointercancel=()=>drag=null;
  panel.append(row)
 }
 slider('arc','環繞角度',-360,360,1,'°');slider('bend','平移曲度',-100,100,1,'%');
 panel.insertAdjacentHTML('beforeend','<div><label><input id="pMon" type="checkbox">手持感</label><label><input id="pMlink" type="checkbox">連結 X / Y</label></div>');
 slider('speed','速度',.1,4,.1,'×');slider('x','X 搖幅',0,2,.01,'°');slider('y','Y 搖幅',0,2,.01,'°');
 document.getElementById('studio').append(panel);
 let drag=null;
 function sync(){
  const o=shotMotion(read());
  for(const k of ['speed','x','y','bend','arc']){
   const input=el('M'+k);
   input.value=o[k];input.nextElementSibling.textContent=o[k]+input.dataset.suffix;
   input.disabled=k==='arc'?!o.target:k==='bend'?false:!o.on
  }
  for(const k of ['on','link'])el('M'+k).checked=o[k];
  el('Unlock').disabled=!o.target;
  el('MotionHint').textContent=o.target?'已鎖定空間點 · 按播放預覽環繞':'瞄準目標再鎖定。平移曲度需要兩個機位幀。'
 }
 function update(k,v,begin=true){
  const o=shotMotion(read());o[k]=v;
  if(o.link&&(k==='x'||k==='y'||k==='link'))o.x=o.y=k==='y'?o.y:o.x;
  write(o,begin);drag=k;sync()
 }
 for(const k of ['on','link'])el('M'+k).onchange=e=>update(k,e.target.checked);
 function close(){panel.hidden=true;button.setAttribute('aria-pressed','false');drag=null}
 button.onclick=()=>{
  if(!panel.hidden)return close();
  if(prepare?.()===false)return;
  sync();panel.hidden=false;button.setAttribute('aria-pressed','true')
 };
 el('MotionDone').onclick=close;
 el('MotionReset').onclick=()=>{write(shotMotion(),true);sync()};
 el('Pick').onclick=()=>{
  const point=pick();
  if(!point){notify('畫面中心未有目標，請瞄準實物');return}
  const o=shotMotion(read());o.target=point;o.arc=o.arc||60;write(o,true);sync()
 };
 el('Unlock').onclick=()=>{write({...shotMotion(read()),target:null,arc:0},true);sync()};
 for(const name of ['pointerdown','pointermove','touchstart','touchmove','wheel','keydown'])panel.addEventListener(name,e=>e.stopPropagation());
 document.addEventListener('pointerdown',e=>{if(!panel.hidden&&!panel.contains(e.target)&&!button.contains(e.target))close()},true);
 return {close,sync}
}

// Target coordinates are sampled when the user opens the picker. The host
// resolves its floor and collision rules before committing an undoable edit.
function mountSpawn({actors,pick,place,ready,notify}){
 const $=id=>document.getElementById(id),panel=document.createElement('div');
 panel.id='pSpawnList';panel.hidden=true;panel.setAttribute('role','group');
 panel.setAttribute('aria-label','選擇放置角色');$('studio').append(panel);
 const close=()=>{panel.hidden=true;panel.replaceChildren()};
 $('pSpawn').onclick=()=>{
  if(!panel.hidden)return close();
  if(!ready())return notify('請先返回鏡頭軌並暫停播放或錄製');
  const hit=pick();
  if(!hit)return notify('請將中心圓圈對準地面');
  const title=document.createElement('strong');title.textContent='放置角色到圓圈位置';panel.append(title);
  for(const p of [...actors(),null]){
   const item=document.createElement('button');item.type='button';
   item.textContent=p?p.name:'取消';
   item.onclick=()=>{
    close();if(!p||!ready())return;
    const error=place(p,hit);notify(error||('已放置 '+p.name))
   };
   panel.append(item)
  }
  panel.hidden=false
 };
 document.addEventListener('pointerdown',e=>{if(!panel.hidden&&!panel.contains(e.target)&&!$('pSpawn').contains(e.target))close()},true);
 return {close}
}
  // POC LENS END
  const studio=$('studio'), film=$('film'), rig=$('rig'), camMessage=$('camTip'), alt=$('alt'), saveClip=$('saveClip');
  const cineCam=new T.PerspectiveCamera(46,16/9,.012,40);
  const pinLayer=new T.Group();scene.add(pinLayer);
  const guide=new T.Line(new T.BufferGeometry(),new T.LineBasicMaterial({color:0xffce69,depthTest:false,transparent:true}));
  guide.renderOrder=6000;pinLayer.add(guide);
  let livePause=false,studioOn=false,selectedPin=0,camDrag=null,playing=false,live=false,elapsed=0,seconds=6,rec=null,step=0,recordUrl='',previewCtx;
  const pins=[pos(.678,.37,1.262),pos(.713,2.98,1.902),pos(-.96,4.1,1.36)],initialPins=pins.map(p=>p.clone());
  const marks=[],pickButtons=[$('camA'),$('camB'),$('camT'),$('camPan')];
  const aimQ=new T.Quaternion(),smoothP=new T.Vector3();
  // Sound is generated room tone. No microphone or device audio is captured.
  let ac,bed,level,audioBus,airOn=false,airWanted=true;
  const airButtons=[$('air'),$('camAir')];
  function airLabel(){
    for(const b of airButtons){
      b.textContent=airOn?'冷氣聲 開':'冷氣聲 關';
      b.setAttribute('aria-pressed',String(airOn));
    }
  }
  function playAir(on){
    try{
      if(on&&!bed){
        const Context=window.AudioContext||window.webkitAudioContext;
        if(!Context)return;
        ac=new Context();
        const bytes=atob($('airPCM').textContent.trim());
        const pcm=new Int16Array(Uint8Array.from(bytes,ch=>ch.charCodeAt(0)).buffer);
        const buf=ac.createBuffer(1,pcm.length,24000),data=buf.getChannelData(0);
        for(let n=0;n<pcm.length;n++)data[n]=pcm[n]/32768;
        bed=ac.createBufferSource();bed.loop=true;bed.buffer=buf;
        level=ac.createGain();level.gain.value=0;bed.connect(level);level.connect(ac.destination);
        if(ac.createMediaStreamDestination){audioBus=ac.createMediaStreamDestination();level.connect(audioBus)}
        bed.start();
      }
      if(on&&ac.state!=='running')ac.resume().catch(()=>{airOn=false;airLabel()});
      airOn=on;
      if(level)level.gain.setTargetAtTime(on ? .38 : 0,ac.currentTime,.05);
    }catch{airOn=false}
    airLabel();
  }
  function wakeAir(){if(airWanted&&(!airOn||ac?.state!=='running'))playAir(true)}
  for(const b of airButtons)b.onclick=()=>{airWanted=!airOn;playAir(airWanted)};
  host.addEventListener('pointerdown',e=>{if(e.target===gl)wakeAir()});
  window.addEventListener('keydown',e=>{if(/^[wasd]$/i.test(e.key)&&e.target?.tagName!=='INPUT')wakeAir()});
  document.addEventListener('visibilitychange',()=>{if(!ac||!airOn)return;if(document.hidden&&!rec)ac.suspend().catch(()=>{});else if(!document.hidden)wakeAir()});
  airLabel();
  const pan=$('panAngle'),tilt=$('tiltAngle');
  function angles(f){
    if(f.manual&&Number.isFinite(f.yaw))return [f.yaw,f.pitch];
    const d=f.aim.clone().sub(f.eye);
    return [Math.atan2(d.x,-d.z)*180/Math.PI,Math.atan2(d.y,Math.hypot(d.x,d.z))*180/Math.PI];
  }
  function anglePoint(eye,p,t,r){
    const x=p*Math.PI/180,y=t*Math.PI/180;
    return new T.Vector3(Math.sin(x)*Math.cos(y),Math.sin(y),-Math.cos(x)*Math.cos(y)).multiplyScalar(r).add(eye);
  }
  function displayAngles(f){
    const [p,t]=angles(f);
    pan.value=Math.abs(p)<=360?p:p%360;tilt.value=t;
    $('panRead').textContent=Math.round(p)+'°';$('tiltRead').textContent=Math.round(t)+'°';
  }
  function adjustAngles(p,t){
    if(playing||live)return;
    const f=editPose();if(!f)return;
    aimAngles(f,p,t);
    pinSelect(0);
    camMessage.textContent=frames.length?'已記低第 '+(activeKey+1)+' 幀角度。拖動目標可重新對準。':'按 ＝ 儲存第一幀';
  }
  pan.oninput=tilt.oninput=()=>adjustAngles(+pan.value,+tilt.value);
  const monitor=$('monitor'),rigHome=rig.parentElement,resetHome=$('camReset').parentElement,filmTouches=new Map();
  let touchDistance=0;
  function placeControls(){
    if(!mobile)return;
    releaseStick();keys.clear();swivel=null;filmTouches.clear();
    const full=studioOn&&studio.classList.contains('large');
    if(full){monitor.append(stick);$('touchRig').append(rig);$('phoneTools').prepend($('camAir'));$('phoneTools').append($('camReset'))}
    else{host.insertBefore(stick,$('lightAction'));rigHome.prepend(rig);rigHome.insertBefore($('camAir'),$('closeCam'));resetHome.append($('camReset'))}
    $('bigCam').textContent=full?'平面圖':'放大';
    $('bigCam').setAttribute('aria-label',full?'返回平面圖':'放大取景窗');
    $('closeLarge').textContent='返回行路';
    $('snapCam').textContent='影相';
    rig.options[0].text='路軌';rig.options[1].text='升降';rig.options[2].text='手持';
    if(full)studio.scrollTop=0;
  }
  function pinchLength(){
    const [a,b]=filmTouches.values();
    return Math.max(1,Math.hypot(a.x-b.x,a.y-b.y));
  }
  film.addEventListener('pointerdown',e=>{
    if(e.pointerType!=='touch'||playing&&!live&&!rec)return;
    filmTouches.set(e.pointerId,{x:e.clientX,y:e.clientY});
    film.setPointerCapture(e.pointerId);
    if(filmTouches.size>1){
      swivel=null;touchDistance=pinchLength();e.stopImmediatePropagation();e.preventDefault()
    }
  },true);
  film.addEventListener('pointermove',e=>{
    if(!filmTouches.has(e.pointerId))return;
    filmTouches.set(e.pointerId,{x:e.clientX,y:e.clientY});
    if(staged||filmTouches.size!==2||playing&&!live&&!rec)return;
    const dist=pinchLength(),f=rec?{mm:10.125/Math.tan(T.MathUtils.degToRad(cineCam.fov/2))}:live?currentCamera():editPose();
    if(f&&touchDistance>0){
      const mm=T.MathUtils.clamp(f.mm*dist/touchDistance,8,300);
      if(live||rec)takeLens(mm);else setChannel('mm',mm);
      $('lensRead').textContent=mm.toFixed(1)+' mm';
    }
    touchDistance=dist;
  },true);
  for(const type of ['lostpointercapture','pointerup','pointercancel'])film.addEventListener(type,e=>filmTouches.delete(e.pointerId));
  const take=$('takeDialog');
  let fileForPhone=null,photoLink='';
  const downloadType=$('downloadType'),boardType=$('boardType'),exportNote=$('exportNote');
  let rawVideo=null,encodedURL='',abortConvert=null;
  // MediaRecorder on some browsers reports only "video/mp4", so look for the avcC box too.
  async function nativeH264(blob){
    if(!/^video\/mp4/i.test(blob.type)||/opus|vp0?[89]|av01|hvc1|hev1/i.test(blob.type))return false;
    if(/avc[13]/i.test(blob.type))return true;
    const span=2<<20;
    for(const part of blob.size>span*2?[blob.slice(0,span),blob.slice(-span)]:[blob]){
      const bytes=new Uint8Array(await part.arrayBuffer());
      for(let i=bytes.indexOf(97);i>=0;i=bytes.indexOf(97,i+1))
        if(bytes[i+1]===118&&bytes[i+2]===99&&bytes[i+3]===67)return true;
    }
    return false;
  }
  // Survives a renderer crash, which leaves no JavaScript error. No scene data.
  const traceKey='fm1-export-trace';
  function exportStage(stage,format){
    try{
      if(!stage){localStorage.removeItem(traceKey);return}
      const old=JSON.parse(localStorage.getItem(traceKey)||'null');
      localStorage.setItem(traceKey,JSON.stringify({stage,format:format||old?.format,at:Date.now()}));
    }catch{}
  }
  async function transcode(source,format,report){
    if(format==='mp4'&&await nativeH264(source))return source;
    exportStage('載入轉檔器',format);
    return new Promise((resolve,reject)=>{
      const worker=new Worker(new URL('./codecs/encode.js?v=62',import.meta.url));
      const end=(error,bytes)=>{
        worker.terminate();abortConvert=null;
        if(error)reject(Error(error));else resolve(bytes instanceof Blob?bytes:new Blob([bytes],{type:format==='mov'?'video/quicktime':'video/mp4'}));
      };
      abortConvert=()=>end('已取消轉檔');
      worker.onerror=()=>end('編碼器未能載入，請重新試一次。');
      worker.onmessageerror=()=>end('未能讀取輸出檔，請再試。');
      worker.onmessage=({data})=>{
        if(data.error||data.bytes)end(data.error,data.bytes);
        else{report('轉檔中 '+data.percent+'%');exportStage('轉檔 '+data.percent+'%')}
      };
      report('準備編碼器…');
      worker.postMessage({source,format});
    });
  }
  function resetDownload(){
    if(encodedURL){URL.revokeObjectURL(encodedURL);encodedURL=''}
    $('fileLink').removeAttribute('href');$('fileLink').removeAttribute('download');
    $('fileLink').hidden=true;$('shareTake').hidden=true;
    $('convertTake').hidden=false;$('convertTake').disabled=false;
    exportNote.textContent=downloadType.value==='mov'?'ProRes 422 Standard · 檔案較大，建議用電腦匯出。':'H.264 · 適合電話播放及分享';
  }
  downloadType.onchange=()=>{boardType.value=downloadType.value;resetDownload()};
  boardType.onchange=()=>downloadType.value=boardType.value;
  $('convertTake').onclick=async()=>{
    if(!rawVideo||abortConvert||$('convertTake').disabled)return;
    const input=rawVideo,fmt=downloadType.value;
    lastExport=null;showExportTools();
    $('movieView').pause();downloadType.disabled=$('convertTake').disabled=true;
    try{
      const blob=await transcode(input,fmt,m=>exportNote.textContent=m);
      if(input!==rawVideo||!take.open)return;
      const name=input.name.replace(/\.[^.]+$/,'')+'.'+fmt;
      fileForPhone=new File([blob],name,{type:blob.type});
      encodedURL=URL.createObjectURL(blob);
      const link=$('fileLink');link.href=encodedURL;link.download=name;link.hidden=false;
      $('shareTake').hidden=true;try{$('shareTake').hidden=!navigator.canShare?.({files:[fileForPhone]})}catch{}
      $('convertTake').hidden=true;
      exportNote.textContent=fmt.toUpperCase()+' · '+(blob.size/1048576).toFixed(1)+' MB · 已準備好';
      offer(blob,name);
    }catch(e){exportNote.textContent=e.message}
    finally{downloadType.disabled=$('convertTake').disabled=false;exportStage(null)}
  };
  function reviewFile(blob,name){
    // A dialog's close event can arrive after the next take has opened.
    if(rawVideo&&abortConvert)abortConvert();
    const photo=blob.type.startsWith('image/');
    fileForPhone=new File([blob],name,{type:blob.type.split(';')[0]});
    if(photoLink)URL.revokeObjectURL(photoLink);
    photoLink=URL.createObjectURL(blob);
    $('stillView').hidden=!photo;$('movieView').hidden=photo;
    (photo?$('stillView'):$('movieView')).src=photoLink;
    $('fileLink').onclick=e=>{if(!photo&&fileForPhone){e.preventDefault();offer(fileForPhone,fileForPhone.name)}};
    $('fileLink').href=photoLink;$('fileLink').download=name;
    $('shareTake').hidden=true;try{$('shareTake').hidden=!navigator.canShare?.({files:[fileForPhone]})}catch{}
    $('videoFormat').hidden=photo;rawVideo=photo?null:new File([blob],name,{type:blob.type});
    $('fileLink').hidden=false;$('convertTake').hidden=photo;
    if(!photo){downloadType.value=boardType.value;resetDownload()}
    if(!take.open)take.showModal();
  }
  $('doneTake').onclick=()=>take.close();
  take.onclose=()=>{
    if(take.open)return;
    if(rawVideo&&abortConvert)abortConvert();
    rawVideo=null;if(encodedURL){URL.revokeObjectURL(encodedURL);encodedURL=''}
    $('movieView').pause();$('movieView').removeAttribute('src');$('movieView').load();
    $('stillView').removeAttribute('src');fileForPhone=null;
    const old=photoLink;photoLink='';setTimeout(()=>URL.revokeObjectURL(old),30000);
  };
  $('shareTake').onclick=async()=>{
    try{await navigator.share({files:[fileForPhone]})}catch(e){if(e.name!=='AbortError')notifyShot('請用「下載」儲存檔案')}
  };
  for(const mm of [18,24,35,50,85]){
    const button=document.createElement('button');
    button.textContent=mm;button.dataset.focal=mm;button.setAttribute('aria-label',mm+' mm');
    button.onclick=()=>{
      if(live||rec)takeLens(mm);
      else if(!playing)setChannel('mm',mm);
    };
    $('focalStops').appendChild(button);
  }
  $('focalStops').insertAdjacentHTML('beforeend','<span>mm</span>');
  function updatePhone(){
    if(!mobile||!studio.classList.contains('large'))return;
    const mm=10.125/Math.tan(T.MathUtils.degToRad(cineCam.fov/2));
    $('phoneHeight').textContent='高度 '+cineCam.position.y.toFixed(2)+' m';
    $('lensRead').textContent=mm.toFixed(1)+' mm';
    for(const b of $('focalStops').querySelectorAll('button')){
      b.setAttribute('aria-pressed',String(Math.abs(mm-Number(b.dataset.focal))<.05));b.disabled=playing&&!live&&!rec;
    }
  }

  let takeMotion=null;
  function recordControl(){
    if(cameraBlocked())return null;
    if(!rec)return live?currentCamera():editPose();
    takeMotion.changed=true;
    return takeMotion;
  }
  function takeLens(mm){
    const f=recordControl();if(!f)return;
    f.mm=mm;setupLens(mm);dirty=true;
  }
  let swivel=null;
  film.onpointerdown=e=>{
    if((playing&&!live&&!rec&&!movement)||swivel||e.button!==0)return;
    film.focus({preventScroll:true});
    wakeAir();

    const [p,t]=takeMotion?[takeMotion.pan,takeMotion.tilt]:angles(currentCamera());
    swivel={p,t,x:e.clientX,y:e.clientY,id:e.pointerId,moved:false};
    film.setPointerCapture(e.pointerId);e.preventDefault();
  };
  film.onpointermove=e=>{
    if(!swivel||swivel.id!==e.pointerId)return;
    if(!swivel.moved){
      if(Math.hypot(e.clientX-swivel.x,e.clientY-swivel.y)<3)return;
      swivel.moved=true;
      if(!staged&&!movement&&!live&&!rec){
        const f=editPose();if(!f){swivel=null;return}
        [swivel.p,swivel.t]=angles(f);
      }
    }
    if(movement||staged&&!playing){
      const r=(movement||staged).view.rotation,k=2.8/Math.max(1,film.clientWidth);
      r.y-=(e.clientX-swivel.x)*k;
      r.x=T.MathUtils.clamp(r.x-(e.clientY-swivel.y)*k,-1.16,.95);
      swivel.x=e.clientX;swivel.y=e.clientY;dirty=true;return;
    }
    if(live){
      turn(e.clientX-swivel.x,e.clientY-swivel.y);
      swivel.x=e.clientX;swivel.y=e.clientY;return;
    }
    const rect=film.getBoundingClientRect();
    if(takeMotion){
      takeMotion.pan=swivel.p+(e.clientX-swivel.x)*135/rect.width;
      takeMotion.tilt=swivel.t-(e.clientY-swivel.y)*78/rect.height;
      takeMotion.changed=true;dirty=true;return;
    }
    adjustAngles(swivel.p+(e.clientX-swivel.x)*135/rect.width,swivel.t-(e.clientY-swivel.y)*78/rect.height);
  };
  film.onlostpointercapture=film.onpointercancel=()=>{swivel=null};
  film.onpointerup=e=>{
    const tap=swivel&&swivel.id===e.pointerId&&!swivel.moved;swivel=null;
    if(!tap||!actorTake()||playing&&!movement||quickPlan||chase)return;
    const rect=film.getBoundingClientRect(),w=Math.min(rect.width,rect.height*film.width/film.height),h=w*film.height/film.width;
    const x=(e.clientX-rect.left-rect.width/2)*2/w,y=(rect.top+rect.height/2-e.clientY)*2/h;
    if(Math.abs(x)>1||Math.abs(y)>1)return;
    const cam=third;cam.updateMatrixWorld();
    ray.setFromCamera(new T.Vector2(x,y),cam);
    const hit=ray.intersectObjects([geometry,waterRoot,treeGroup].filter(o=>o.visible),true).find(h=>{
      for(let o=h.object;o;o=o.parent)if(!o.visible)return false;
      return true;
    });
    if(!hit)return;
    let action=null,item=null;
    for(let o=hit.object;o;o=o.parent){
      const id=o.userData.layout;
      if(id&&catalog[id])item=catalog[id];
      if(o===waterRoot||waterParts.some(w=>w.obj===o)){action='take';break}
      if(o===treeGroup){action='tree';break}
      if(/Market lift · (call|push|chevron|inner|speaker|display)/.test(o.name)){action='lift';break}
      if(/^(Threshold · granite tread|Stair tread|Step · tread)/.test(o.name))action='ledge';
      if(!action&&['chair','stool'].includes(id))action=id;
    }
    if(action){
      const ids=studioActions();
      if(ids.includes('stand')&&['chair','stool','ledge'].includes(action))action='stand';
      if(action==='take'&&ids.includes('drop'))action='drop';
      if(ids.includes(action))studioAction(action);else notifyShot('行近啲 · '+prompts[action]);
    }else if(item)notifyShot(item.name+' · '+hit.distance.toFixed(2)+' m');
  };
  function movePin(v,x,y,z){
    const f=currentCamera();
    if(v===f.eye&&f.manual)f.aim.add(new T.Vector3(x-v.x,y-v.y,z-v.z));
    if(v===f.aim)f.manual=false;
    v.set(x,y,z);displayAngles(f);
  }
  function makeMarks(){
    if(marks.length)return;
    for(let i=0;i<3;i++){
      const d=document.createElement('canvas');d.width=d.height=128;
      const c=d.getContext('2d');c.fillStyle=['#ffd077','#96d6ee','#f67855'][i];c.strokeStyle='#252922';c.lineWidth=7;
      c.beginPath();c.arc(64,64,57,0,Math.PI*2);c.fill();c.stroke();
      c.fillStyle='#191f1b';c.font='bold 70px system-ui';c.textAlign='center';c.fillText(['◉','B','+'][i],64,87);
      const texture=new T.CanvasTexture(d);texture.colorSpace=T.SRGBColorSpace;
      const sprite=new T.Sprite(new T.SpriteMaterial({map:texture,transparent:true,depthTest:false,depthWrite:false}));
      sprite.renderOrder=6010+i;pinLayer.add(sprite);marks.push(sprite);
    }
  }
  function pinSelect(i){
    if(!frames.length&&draftCamera){
      displayAngles(draftCamera);showTime(seek??0);
      $('timecode').textContent='CAM  ·  '+positionTime().toFixed(2)+' s';
      $('altLabel').textContent=i===2?'目標高度':'機位高度';
    }else if(frames.length){
      seek=null;displayAngles(currentCamera());showTime(currentCamera().at/timeline());$('rehearse').textContent='▶ 預覽';
      $('timecode').textContent='K'+(activeKey+1)+'   '+currentCamera().at.toFixed(1)+' s';
      $('altLabel').textContent=i===2?'目標高度':'機位高度';
    }
    selectedPin=i;pickButtons.forEach((b,k)=>b.setAttribute('aria-pressed',String(k===i)));
    alt.disabled=i===3||live;alt.value=pins[i]?.y??1.5;
    $('altValue').textContent=i===3?'—':Number(alt.value).toFixed(2)+' m';
    camMessage.textContent=live?'拖曳轉頭，行路控制鏡頭。撳停止返回平面圖。':i===3?'拖地圖平移，雙指縮放。':mobile?'拖取景窗轉鏡，雙指變焦。撳地圖擺機位或目標。':'拖取景窗轉鏡 · WASD 移動 · Q 降 E 升 · 空白鍵播放或暫停 · R 錄影／停機';
    dirty=true;
  }
  function studioPointer(e,start){
    if(!studioOn||cameraBlocked()||quickPlan||live||playing||countdown||staged||pointers.size!==1)return false;
    const [x,y]=editorPoint(e);
    if(start){
      if(selectedPin===3)return false;
      const near=pins.findIndex((v,i)=>i!==1&&Math.hypot(v.x-x,-v.z-y)<.215*span);
      if(near<0||seek!==null&&keyAt(positionTime())<0)return false;
      pinSelect(near);
      camDrag=e.pointerId;
    }
    if(camDrag!==e.pointerId)return false;
    if(frames.length)seek=null;const v=pins[selectedPin];
    movePin(v,T.MathUtils.clamp(x,-11.91,6.6),v.y,T.MathUtils.clamp(-y,-7.2,7.5));
    if(selectedPin<2&&!canWalk(v.x,v.z,true))camMessage.textContent='機位接近牆身或傢俬，請檢查取景窗。';
    dirty=true;return true;
  }
  function setupLens(mm=currentCamera()?.mm||24){
    cineCam.fov=T.MathUtils.radToDeg(2*Math.atan(10.125/mm));
    cineCam.updateProjectionMatrix();
  }
  const keyStrip=$('keyStrip'),hold=$('hold'),scrub=$('scrub'),filmTarget=new T.Vector3();
  const keyGroup=new Set();
  let keyAnchor=null,noCameraSelection=false;
  function groupReset(){
    keyAnchor=null;keyGroup.clear();noCameraSelection=false;
  }
  function groupHas(i){return !selectedEvent&&!noCameraSelection&&(keyGroup.size?keyGroup.has(frames[i]):activeKey===i)}
  function selectFrame(i,e){
    const f=frames[i],prior=frames[activeKey];
    if(chosenLight)closeLights();if(selectedEvent||staged)arm(null);
    // Command (with or without Option) toggles one instant across linked channels.
    if(e.shiftKey&&!(e.altKey&&(e.metaKey||e.ctrlKey))){
      const a=frames.indexOf(frames.includes(keyAnchor)?keyAnchor:prior);
      keyAnchor=frames[a];if(!e.metaKey&&!e.ctrlKey)keyGroup.clear();
      for(let n=Math.min(a,i);n<=Math.max(a,i);n++)keyGroup.add(frames[n]);
    }else if(e.metaKey||e.ctrlKey){
      if(!keyGroup.size&&prior&&!noCameraSelection)keyGroup.add(prior);
      if(keyGroup.has(f)){
        keyGroup.delete(f);keyAnchor=[...keyGroup].at(-1);
        noCameraSelection=!keyGroup.size;
        if(keyAnchor)activeKey=frames.indexOf(keyAnchor);
        return false;
      }
      keyGroup.add(f);keyAnchor=f;
    }else{
      if(!keyGroup.has(f))keyGroup.clear();
      keyGroup.add(f);keyAnchor=f;
    }
    noCameraSelection=false;activeKey=i;return true;
  }
  let focusKeys=[],focusSelection=new Set();
  let frames=[],activeKey=0,seek=null,timelineClipboard=null;
  // Track flags belong to an edit. Shots and undo checkpoints retain immutable copies.
  // BEGIN PostOfficeCam/visibility.mjs
// Stable actor IDs share the timeline's flags. Never mutate a saved shot.
function setActorVisibility(flags, actors, ids, visible) {
  const requested = new Set(ids);
  let next = flags;
  for (const {id} of actors) {
    if (!requested.has(id) || !flags[id]?.off === visible) continue;
    if (next === flags) next = {...flags};
    const state = {...flags[id]};
    if (visible) delete state.off;
    else state.off = true;
    if (Object.keys(state).length) next[id] = state;
    else delete next[id];
  }
  return next;
}

// One host commit per click, including Show all / Hide all. The host supplies
// the trigger and a collapsible region, and calls sync on load/undo/track edits.
function mountActorVisibility({trigger, panel, actors, change}) {
  const doc = panel.ownerDocument;
  const ids = actors.map(a => a.id);
  const button = (label, fn) => {
    const b = doc.createElement('button');
    b.type = 'button';
    b.textContent = label;
    b.onclick = fn;
    panel.append(b);
    return b;
  };
  const eye = on => '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-width="1.8" width="18" height="18" aria-hidden="true"><path d="M2 12Q12 -3 22 12Q12 27 2 12Z"/><circle cx="12" cy="12" r="3"/>' +
    (on ? '' : '<path d="M3 3l18 18"/>') + '</svg>';
  panel.replaceChildren();
  panel.setAttribute('role', 'group');
  panel.setAttribute('aria-label', '人物顯示');
  trigger.setAttribute('aria-controls', panel.id);
  function expand(open) {
    panel.hidden = !open;
    trigger.setAttribute('aria-expanded', String(open));
  }
  expand(false);
  trigger.onclick = () => expand(panel.hidden);
  const count = doc.createElement('span');
  count.setAttribute('aria-live', 'polite');
  trigger.innerHTML = eye(true);
  trigger.append('人物顯示', count);
  const rows = actors.map(({id, name}) => {
    const b = button(name, () => change([id], b.getAttribute('aria-checked') !== 'true'));
    b.setAttribute('role', 'switch');
    b.setAttribute('aria-label', name);
    const icon = doc.createElement('span');
    b.prepend(icon);
    return {id, b, icon, name};
  });
  const show = button('全部顯示', () => change(ids, true));
  const hide = button('全部隱藏', () => change(ids, false));
  const close = button('完成', () => { expand(false); trigger.focus(); });
  close.className = 'pocDone';
  return function sync(flags, busy = false) {
    let n = 0;
    for (const {id, b, icon, name} of rows) {
      const on = !flags[id]?.off;
      if (on) n++;
      if (b.getAttribute('aria-checked') !== String(on)) {
        b.setAttribute('aria-checked', String(on));
        b.title = (on ? '隱藏 ' : '顯示 ') + name;
        icon.innerHTML = eye(on);
      }
      b.disabled = busy;
    }
    count.textContent = n + '/' + ids.length;
    trigger.disabled = !ids.length;
    show.disabled = busy || n === ids.length;
    hide.disabled = busy || !n;
  };
}
  // END PostOfficeCam/visibility.mjs
  let trackFlags={};
  const blocked=id=>!!(trackFlags[id]?.locked||trackFlags[id]?.off);
  const cameraBlocked=()=>blocked('camera');
  const lockIcon='<rect x="5" y="10" width="14" height="11" rx="2"/><path d="M12 14v3"/>';
  const eyeIcon='<path d="M2 12Q12 -3 22 12Q12 27 2 12Z"/><circle cx="12" cy="12" r="3"/>';
  function trackControls(row,id,label){
    row.querySelector('.layerTools')?.remove();
    const tools=document.createElement('div');
    tools.className='layerTools';row.dataset.layer=id;
    const state=trackFlags[id]||{};
    row.classList.toggle('layerOff',!!state.off);
    row.classList.toggle('layerReadOnly',blocked(id));
    for(const key of ['locked','off']){
      const lock=key==='locked',on=!!state[key],button=document.createElement('button');
      const text=!lock&&catalog[id]?.actor?(on?'顯示 ':'隱藏 ')+label+' 全身模型':
        (lock?(on?'解鎖':'鎖定'):(on?'啟用':'停用'))+label+'軌';
      button.type='button';button.title=text;button.dataset.switch=key;
      button.setAttribute('aria-label',text);button.setAttribute('aria-pressed',String(on));
      const icon=lock?lockIcon+(on?'<path d="M8 10V7a4 4 0 0 1 8 0v3"/>':'<path d="M8 10V7a4 4 0 0 1 8 0"/>')
        :eyeIcon+(on?'<path d="M3 3l18 18"/>':'');
      button.innerHTML='<svg aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round">'+icon+'</svg>';
      button.disabled=!!(playing||countdown||reelBusy);
      button.onclick=()=>{
        if(playing||countdown||reelBusy||editPointers.size)return;
        if(!lock&&catalog[id]?.actor)return changeVisibility([id],on);
        checkpoint();
        const updated={...state,[key]:!on};
        trackFlags={...trackFlags,[id]:updated};
        if(!updated.off&&!updated.locked)delete trackFlags[id];
        if(id==='lights')closeLights();
        if(id===staged?.p.id||id===selectedEvent?.actor){
          if(staged?.p.id===id)parkedStage=stageSnapshot();
          arm(null);
        }
        if(id==='camera'){camDrag=null;swivel=null;stopChase()}
        keys.clear();releaseStick();refreshRail();dirty=true;
        saveProject();checkpoint();
      };
      tools.append(button);
    }
    row.append(tools);
  }
  // A live camera exists independently of the user's timeline.
  let draftCamera=null;
  const easeMenu=$('easeMenu');
  easeMenu.onchange=()=>{
    if(cameraBlocked()||playing||!frames.length||selectedEvent)return;
    checkpoint();
    for(const [i,f] of frames.entries())if(groupHas(i))f.keyEase=easeMenu.value;
    dirty=true;saveProject();checkpoint();
  };
  const currentCamera=()=>frames[activeKey]??draftCamera;
  // Copy all camera channels and the hold, never the source time or mutable references.
  function copyPose({eye,aim,bank,mm,manual,yaw,pitch,wait,ease,keyEase,focus,aperture}){
    return {eye:eye.clone(),aim:aim.clone(),bank,mm,manual,yaw,pitch,wait,ease,keyEase,focus,aperture};
  }
  function syncClipboard(){
    const copy=$('copyKey'),paste=$('pasteKey'),item=timelineClipboard;
    const kind=selectedEvent?'角色事件':chosenLight?'燈光效果':'關鍵幀';
    const busy=playing||!!countdown||reelBusy||quickPlan;
    copy.disabled=busy||(!selectedEvent&&!chosenLight&&(!frames.length||noCameraSelection));
    paste.disabled=busy||!item||(item.keys?cameraBlocked():item.clip.actor?
      actorLock||blocked(staged?.p.id??item.clip.actor):blocked('lights'));
    const target=item?.clip?(item.clip.actor?(staged?.p.name??catalog[item.clip.actor].name)+' 嘅角色事件':'燈光效果'):'關鍵幀';
    copy.title='複製'+kind+' (⌘C / Ctrl+C)';
    paste.title='貼上'+target+'至播放頭 (⌘V / Ctrl+V)';
  }
  const cloneClip=c=>typeof structuredClone==='function'?structuredClone(c):JSON.parse(JSON.stringify(c));
  $('copyKey').onclick=()=>{
    if(playing||rec||live||countdown||reelBusy||quickPlan)return;
    const clip=selectedEvent||chosenLight;
    if(clip){
      timelineClipboard={clip:cloneClip(clip)};
      syncClipboard();
      return notifyShot('已複製 '+(clip.actor?catalog[clip.actor].name+' 嘅動作':'燈光效果')+' · '+(clip.end-clip.start).toFixed(2)+' s');
    }
    const i=frames.length?activeKey:-1;
    if(i<0||playing||rec||live)return;
    timeline();
    const group=frames.filter((f,j)=>groupHas(j));
    if(!group.length)return;
    timelineClipboard={keys:group.map(f=>({...copyPose(f),delta:f.at-group[0].at}))};
    syncClipboard();
    notifyShot(group.length>1?'已複製 '+group.length+' 粒關鍵幀':'已複製 K'+(i+1));
  };
  $('pasteKey').onclick=()=>{
    if(!timelineClipboard||playing||rec||live||countdown||reelBusy||quickPlan)return;
    if(timelineClipboard.clip)return pasteClip(timelineClipboard.clip);
    const keyClipboard=timelineClipboard.keys;
    if(cameraBlocked())return;
    const total=timeline(),time=positionTime(),replacing=keyAt(time)>=0;
    if(time+keyClipboard.at(-1).delta>total+1e-7)return notifyShot('時間軸剩餘位置不足，請將播放頭移前');
    const list=frames.map(f=>({...f})),pasted=[];
    for(const src of keyClipboard){
      const at=Math.min(total,time+src.delta);
      const hit=list.findIndex(f=>!pasted.includes(f)&&Math.abs(f.at-at)<tolerance);
      const key={...copyPose(src),at:hit>=0?list[hit].at:at};
      if(hit>=0)list[hit]=key;else list.push(key);
      pasted.push(key);
    }
    list.sort((a,b)=>a.at-b.at);
    let budget=total-1,clipped=false;
    // Preserve all existing key times, shortening only holds that no longer fit.
    for(const f of [...list.filter(f=>!pasted.includes(f)),...pasted]){
      const available=(list[list.indexOf(f)+1]?.at??total)-f.at;
      const wait=Math.max(0,Math.min(f.wait,available,budget));
      if(f.wait-wait>1e-6)clipped=true;
      budget-=wait;f.wait=wait;
    }
    let holds=0;
    const times=list.map(f=>{const t=f.at-holds;holds+=f.wait;return t});
    if(total-holds>3600+1e-7){notifyShot('運鏡超過 3600 秒，請先縮短片長');return}
    checkpoint();
    if(selectedEvent||staged)arm(null);
    frames=list;activeKey=list.indexOf(pasted[0]);
    groupReset();keyAnchor=pasted[0];pasted.forEach(f=>keyGroup.add(f));
    setTravel(times,total-holds);
    syncFrame();pinSelect(0);syncTotal();saveProject();checkpoint();
    notifyShot((pasted.length>1?'已貼上 '+pasted.length+' 粒關鍵幀':replacing?'已取代 K'+(activeKey+1):'已貼上新幀')+(clipped?' · 已縮短停留以保留其他幀時間':''));
  };
  function resetFrames(){
    frames=[];focusKeys=[];focusSelection.clear();
    draftCamera={at:0,u:0,keyEase:'flow',eye:initialPins[0].clone(),aim:initialPins[2].clone(),wait:0,bank:0,mm:24,manual:false};
    if(walkReturn?.entry){
      const l=walkReturn.entry.camera;
      draftCamera.eye.copy(l);draftCamera.mm=sessionOptics?.mm??l.mm;
      if(sessionOptics)Object.assign(draftCamera,{aperture:sessionOptics.f,focus:sessionOptics.focus});
      aimAngles(draftCamera,l.pan*180/Math.PI,l.tilt*180/Math.PI);
    }
    activeKey=0;seek=null;
    syncFrame();
  }
  // A removed hold becomes empty travel time, keeping the clip and all other keys in place.
  function motionTime(){return T.MathUtils.clamp(Number($('duration').value)||6,1,3600)}
  function timeline(){
    let holds=0;
    const travel=motionTime();
    for(const f of frames){f.at=travel*f.u+holds;holds+=f.wait}
    return travel+holds;
  }
  const rail=$('keyRail'),seg=$('segment');
  // Editor uses the same axes as the Blender floor plan. Three's Y points up.
  const rows=$('channelRows');
  const channels=[
    ['X 位置','x',-11.91,6.6,.01],['Y 位置','y',-7.5,7.2,.01],['Z 高度','z',.055,12,.01],
    ['X 俯仰 °','pitch',-36000,36000,.1],['Y 橫滾 °','bank',-36000,36000,.1],['Z 水平 °','yaw',-36000,36000,.1],
    ['焦距 mm','mm',8,300,1],['目標 X','tx',-100,100,.01],['目標 Y','ty',-100,100,.01],['目標 Z','tz',-100,100,.01],['光圈 f/','aperture',1,22,.1]
  ];
  const inputs=[],lanes=[];
  function positionTime(){return playing?originTime+step*seconds:seek===null?(currentCamera()?.at??0):seek*timeline()}
  const tolerance=.008;
  function keyAt(t){return frames.findIndex(f=>Math.abs(f.at-t)<tolerance)}
  function jumpKey(i){
    if(rec||live||!frames[i])return;
    if(playing)stopShot();
    groupReset();if(selectedEvent)arm(null);activeKey=i;syncFrame();pinSelect(0);
  }
  function navigate(sign){
    const t=positionTime();
    let i=sign<0?frames.length-1:frames.findIndex(f=>f.at>t+tolerance);if(sign<0)while(i>=0&&frames[i].at>=t-tolerance)i--;
    if(i<0)seekTo(sign<0?0:1);else jumpKey(i);
  }
  $('prevKey').onclick=()=>navigate(-1);
  $('nextKey').onclick=()=>navigate(1);
  $('trackToggle').onclick=()=>{
    rows.hidden=!rows.hidden;
    $('trackToggle').setAttribute('aria-expanded',String(!rows.hidden));
    $('trackToggle').title=rows.hidden?'展開參數':'收起參數';
    $('trackToggle').setAttribute('aria-label',$('trackToggle').title);
    if(!rows.hidden&&!studio.classList.contains('large'))studio.scrollTop=studio.scrollHeight;
    dirty=true;
  };
  function updateChannels(f){
    const [p,t]=angles(f);
    const values=[f.eye.x,-f.eye.z,f.eye.y,t,f.bank,p,f.mm,f.aim.x,-f.aim.z,f.aim.y,f.aperture??2.8];
    inputs.forEach((input,i)=>{
      if(document.activeElement!==input||playing)input.value=+values[i].toFixed(i===6?2:i>=3&&i<=5?2:3);
    });
    const lens=$('lens'),custom=$('customLens');
    $('lensRead').textContent=f.mm.toFixed(1)+' mm';
    let value=+f.mm.toFixed(2)+' mm';
    if(![18,24,35,50,85].includes(f.mm)){
      const opt=custom||document.createElement('option');
      opt.id='customLens';opt.textContent=value;
      if(!custom)lens.append(opt);
    }else custom?.remove();
    lens.value=value;
    if(!live&&selectedPin!==3){
      let h=(selectedPin===2?f.aim:f.eye).y;
      alt.value=h;$('altValue').textContent=h.toFixed(2)+' m';
    }
  }
  function aimAngles(f,p,t){
    f.manual=true;f.yaw=p;f.pitch=t;
    f.aim.copy(anglePoint(f.eye,p,t,Math.max(.01,f.eye.distanceTo(f.aim))));
  }
  function editPose(){
    if(playing||cameraBlocked())return null;
    releaseFrame();
    if(!frames.length)return draftCamera;
    if(seek!==null){
      const i=keyAt(positionTime());
      if(i!==-1)jumpKey(i);
      else if(!insertHere())return null;
    }
    return currentCamera();
  }
  function setChannel(k,v){
    const f=editPose();if(!f)return;
    const [p,t]=angles(f);
    if(k==='aperture'){
      f.aperture=v;f.focus ||= focusAt(cineCam);
    }else if(k==='mm'||k==='bank')f[k]=v;
    else if(k==='pitch'||k==='yaw')aimAngles(f,k==='yaw'?v:p,k==='pitch'?v:t);
    else{
      const target=k.length>1,axis=k.at(-1),a=target?f.aim:f.eye;
      const b=a.clone();b[{x:'x',y:'z',z:'y'}[axis]]=axis==='y'?-v:v;
      if(!target&&!f.manual)aimAngles(f,p,t);
      movePin(a,b.x,b.y,b.z);
    }
    pinSelect(0);updateChannels(f);
  }
  // Clicking empty space seeks. A drag on the key lanes selects instead.
  // The bottom scrubber and C remain dedicated to continuous seeking.
  function scrubLine(line){
    let drag;
    function cancel(){drag?.box?.remove();drag=null}
    line.onpointerdown=e=>{
      if(e.target.closest('button')||rec||movement||live||countdown||reelBusy||chase||e.button!==0||drag)return;
      if(playing)seekTo(playFraction());
      e.preventDefault();
      line.setPointerCapture(e.pointerId);
      const base=e.shiftKey||e.metaKey||e.ctrlKey?frames.filter((f,i)=>groupHas(i)):[];
      drag={id:e.pointerId,x:e.clientX,y:e.clientY,base};
    };
    line.onpointermove=e=>{
      if(!drag||drag.id!==e.pointerId)return;
      const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
      if(!drag.box&&Math.hypot(dx,dy)<4)return;
      if(!drag.box){
        drag.box=document.createElement('div');drag.box.className='keyMarquee';
        (document.fullscreenElement||document.body).append(drag.box);
      }
      const x=Math.min(drag.x,e.clientX),y=Math.min(drag.y,e.clientY);
      const w=Math.abs(dx),h=Math.abs(dy);
      const slots=[rail,...lanes].map(l=>l.getBoundingClientRect())
        .filter(r=>r.width&&r.top<=y+h&&r.bottom>=y);
      const total=timeline();
      drag.hit=frames.filter(f=>drag.base.includes(f)||slots.some(r=>{
        const cx=r.left+f.at*r.width/total;
        return cx>=x-4&&cx<=x+w+4;
      }));
      Object.assign(drag.box.style,{left:x+'px',top:(y-Math.max(0,12-h)/2)+'px',width:w+'px',height:Math.max(12,h)+'px'});
      drag.box.dataset.count=drag.hit.length;
      for(const lane of [rail,...lanes])lane.querySelectorAll('.keyDot').forEach((dot,i)=>dot.classList.toggle('inBox',drag.hit.includes(frames[i])));
    };
    line.onpointerup=e=>{
      if(!drag||drag.id!==e.pointerId)return;
      line.onpointermove(e);
      const {hit}=drag;
      cancel();
      for(const dot of document.querySelectorAll('.inBox'))dot.classList.remove('inBox');
      if(hit){
        if(!hit.length){groupReset();noCameraSelection=true;showTime(positionTime()/timeline());return}
        const head=positionTime()/timeline();
        if(chosenLight)closeLights();
        if(selectedEvent||staged)arm(null);
        groupReset();hit.forEach(f=>keyGroup.add(f));
        activeKey=frames.indexOf(hit[0]);keyAnchor=hit[0];
        syncFrame();seekTo(head);
        notifyShot('已選 '+hit.length+' 粒關鍵幀');
      }else{
        const rect=line.getBoundingClientRect();
        const fraction=T.MathUtils.clamp((e.clientX-rect.left)/rect.width,0,1);
        groupReset();magneticSeek(fraction,rect.width);
      }
    };
    line.onlostpointercapture=line.onpointercancel=e=>{
      if(!drag||drag.id!==e.pointerId)return;
      cancel();for(const dot of document.querySelectorAll('.inBox'))dot.classList.remove('inBox');
    };
  }
  scrubLine(rail);
  channels.forEach(([label,k,min,max,inc],j)=>{
    const row=document.createElement('div');
    row.className='trackRow';
    row.style.setProperty('--color',j===6?'#efc87a':['#f08780','#93cd99','#8cbafb'][(j>6?j-7:j)%3]);
    row.innerHTML='<label for="ch-'+k+'">'+label+'</label><input id="ch-'+k+'" type="number" min="'+min+'" max="'+max+'" step="'+inc+'"><div class="trackLine"></div>';
    const input=row.children[1],line=row.lastElementChild;
    input.onchange=()=>{
      if(!playing&&Number.isFinite(input.valueAsNumber)){
        const v=T.MathUtils.clamp(input.valueAsNumber,min,max);
        input.value=v;setChannel(k,v);
      }else dirty=true;
    };
    input.onkeydown=e=>{if(e.key==='Enter')input.blur()};
    inputs.push(input);lanes.push(line);rows.append(row);scrubLine(line);
  });
  function paintChannels(){
    lanes.forEach((line,j)=>{
      line.replaceChildren();
      frames.forEach((f,i)=>{
        const dot=document.createElement('button');
        dot.textContent='◆';dot.className='keyDot';
        dot.title=channels[j][0]+' · 第 '+(i+1)+' 幀 · 已連結全部鏡頭參數 · ⌘ 或 ⌘⌥ 點選／取消 · Shift 連選';
        dot.setAttribute('aria-label',dot.title);
        bindKey(dot,i,true);line.append(dot);
      });
    });
  }
  // Insert the camera pose on screen, including rotations beyond a full turn.
  function insertHere(){
    if(playing||seek===null)return false;
    const f=sampleCamera(seek),a=frames[f.i],b=frames[f.i+1],time=seek*timeline();
    if(time<frames[0].at){
      activeKey=0;
      frames.unshift({...f,u:time/motionTime(),wait:0,keyEase:'flow'});
      syncFrame();pinSelect(0);return true;
    }
    let dt=time-a.at-a.wait,wait=0;
    if(dt<0){
      wait=-dt;a.wait=time-a.at;dt=0;
    }
    if(dt>0&&b&&(b.at-time)<.001)return false;
    const u=a.u+dt/motionTime();
    activeKey=f.i+1;
    frames.splice(activeKey,0,{...f,u,wait,keyEase:'flow'});
    syncFrame();pinSelect(0);return true;
  }
  $('keyToggle').onclick=()=>$(keyAt(positionTime())<0?'addKey':'removeKey').click();
  function refreshRail(){
    const total=timeline();
    paintEvents();syncTotal();$('timelineTime').textContent=total.toFixed(2)+' s';
    frames.forEach((f,i)=>{
      const key=keyStrip.children[i],dot=rail.children[2*i+1],rest=rail.children[2*i];
      key.textContent='◆ '+(i+1)+' · '+f.at.toFixed(2)+'s';
      key.setAttribute('aria-pressed',String(groupHas(i)));
      dot.setAttribute('aria-pressed',String(groupHas(i)));
      dot.setAttribute('aria-label','第 '+(i+1)+' 幀，'+f.at.toFixed(2)+' 秒');
      dot.style.left=rest.style.left=(100*f.at/total)+'%';rest.style.width=(100*f.wait/total)+'%';
    });
    seg.disabled=frames.length<2;
    if(seg.disabled){seg.value='';showTime(seek??currentCamera().at/total);return}
    const j=Math.min(activeKey,frames.length-2);
    $('segName').textContent=j===activeKey?'至下幀':'由上幀';
    seg.value=((frames[j+1].u-frames[j].u)*motionTime()).toFixed(2);
    showTime(seek??currentCamera().at/total);
  }
  function setTravel(times,total=motionTime()){
    $('duration').value=total;
    frames.forEach((f,i)=>f.u=times[i]/total);
  }
  // Keep the other shots at their original absolute times. A key can
  // cross another key, but its hold must fit before the next one.
  function retime(drag,seconds){
    const {frame,others,total}=drag;
    const gap=1/30;
    const raw=seconds<.5*gap?0:seconds>total-.5*gap?total:Math.round(seconds*30)/30;
    const wanted=magnet(seconds,drag.scale,drag.group,drag.group.map(f=>drag.times.get(f)-drag.start),drag.head*total,raw);
    if(drag.group.length>1){
      // All members share one delta. Occupied time includes each key's hold.
      const t=f=>drag.times.get(f);
      let lo=-Infinity,hi=Infinity;
      for(const f of drag.group){
        lo=Math.max(lo,-t(f));hi=Math.min(hi,total-f.wait-t(f));
        for(const other of others){
          const d=t(other)-t(f);
          if(d<0)lo=Math.max(lo,d+Math.max(other.wait,gap));
          else hi=Math.min(hi,d-Math.max(f.wait,gap));
        }
      }
      const delta=T.MathUtils.clamp(wanted-drag.start,Math.min(0,lo),Math.max(0,hi));
      let holds=0;
      setTravel(frames.map(f=>{
        const at=t(f)-holds+(keyGroup.has(f)?delta:0);holds+=f.wait;return at;
      }),drag.travel);
      seek=drag.head;refreshRail();dirty=true;
      $('timecode').textContent=drag.group.length+' 幀 · '+delta.toFixed(2)+' s';
      return;
    }
    let at=0,index=-1,distance=Infinity;
    for(let j=0;j<=others.length;j++){
      const prev=others[j-1],next=others[j];
      const lo=prev?prev.at+Math.max(prev.wait,gap):0;
      const hi=next?next.at-Math.max(frame.wait,gap):total-frame.wait;
      if(hi+1e-8<lo)continue;
      const value=T.MathUtils.clamp(wanted,lo,hi);
      if(Math.abs(value-wanted)<distance){
        index=j;at=value;distance=Math.abs(value-wanted);
      }
    }
    if(index<0)return;
    frames=others.slice();frames.splice(index,0,frame);activeKey=index;
    let holds=0;
    const times=frames.map(f=>{
      const t=(f===frame?at:drag.times.get(f))-holds;
      holds+=f.wait;return t;
    });
    setTravel(times,drag.travel);
    seek=drag.head;
    refreshRail();
    rail.querySelector('[data-moving]')?.removeAttribute('data-moving');
    rail.children[2*index+1].dataset.moving='';
    for(const lane of lanes){
      lane.querySelector('[data-moving]')?.removeAttribute('data-moving');
      lane.children[index].dataset.moving='';
    }
    $('timecode').textContent='K'+(index+1)+' · '+frame.at.toFixed(2)+' s';
    dirty=true;
  }
  seg.onchange=()=>{
    if(cameraBlocked())return;
    const j=Math.min(activeKey,frames.length-2);
    const times=frames.map(f=>f.u*motionTime()),prior=times[j+1]-times[j];
    const delta=T.MathUtils.clamp((+seg.value||prior)-prior,Math.max(.04-prior,1-motionTime()),3600-motionTime());
    setTravel(times.map((v,i)=>i>j?v+delta:v),motionTime()+delta);syncFrame();pinSelect(0);
  };
  function bindKey(button,i,onRail){
    let drag;
    button.onpointerdown=e=>{
      if(playing||e.button!==0)return;
      if(drag||chase||countdown||rec||live||reelBusy||!frames[i])return;
      e.preventDefault();e.stopPropagation();
      const before=positionTime()/timeline();
      if(!selectFrame(i,e)||cameraBlocked()){syncFrame();pinSelect(0);seekTo(before);return}
      button.setPointerCapture(e.pointerId);
      const total=timeline(),frame=frames[i];
      drag={id:e.pointerId,x:e.clientX,head:positionTime()/total,total,travel:motionTime(),
        multi:e.shiftKey||e.metaKey||e.ctrlKey,group:[...keyGroup],start:frame.at,frame,others:frames.filter(f=>!keyGroup.has(f)),times:new Map(frames.map(f=>[f,f.at])),
        scale:total/Math.max(1,(onRail?button.parentElement:rail).getBoundingClientRect().width),moved:false};
      if(onRail){
        activeKey=i;hold.value=frame.wait;pins[0]=frame.eye;pins[2]=frame.aim;
        seek=drag.head;refreshRail();
      }
    };
    button.onpointermove=e=>{
      if(!drag||drag.id!==e.pointerId||playing)return;
      const dx=e.clientX-drag.x;
      if(!drag.moved&&Math.abs(dx)<3)return;
      drag.moved=true;
      if(onRail||drag.group.length>1){
        retime(drag,drag.start+dx*drag.scale);
        const i=activeKey;
        const f=frames[i],speed=[];
        if(i>0)speed.push('上一段 '+((f.u-frames[i-1].u)*motionTime()).toFixed(2)+' s');
        if(i+1<frames.length)speed.push('下一段 '+((frames[i+1].u-f.u)*motionTime()).toFixed(2)+' s');
        camMessage.textContent=speed.join('  ·  ');
      }else{
        button.style.transform='translateX('+dx+'px)';button.style.zIndex=3;button.style.position='relative';
      }
    };
    button.onpointerup=e=>{
      if(!drag||drag.id!==e.pointerId)return;
      if(onRail||drag.group.length>1){
        button.onpointermove(e);
        if(drag.moved){
          const head=drag.head;drag=null;
          syncFrame();pinSelect(0);seekTo(head);
          return;
        }
      }
      if(!onRail&&drag.moved){
        const times=frames.map(f=>f.u);
        const x=e.clientX-keyStrip.getBoundingClientRect().left+keyStrip.scrollLeft;
        let j=0;
        for(const k of keyStrip.children)if(x>k.offsetLeft)j=Array.prototype.indexOf.call(keyStrip.children,k);
        const [f]=frames.splice(i,1);frames.splice(j,0,f);
        frames.forEach((v,n)=>v.u=times[n]);activeKey=j;
      }else {activeKey=i;if(!drag.multi){keyGroup.clear();keyGroup.add(frames[i])}}
      const keep=drag.multi?drag.head:null;
      drag=null;syncFrame();pinSelect(0);
      if(keep!==null)seekTo(keep);
    };
    button.onpointercancel=button.onlostpointercapture=()=>{
      if(!drag)return;
      const {head,times,travel}=drag;drag=null;
      frames=[...times.keys()];activeKey=i;
      let holds=0;
      setTravel(frames.map(f=>{const t=times.get(f)-holds;holds+=f.wait;return t}),travel);
      syncFrame();pinSelect(0);seekTo(head);
    };
    button.onclick=e=>{if(playing||e.detail>0)return;selectFrame(i,e);syncFrame();pinSelect(0)};
  }
  function syncFrame(){
    releaseFrame();
    if((!noCameraSelection&&!keyGroup.has(frames[activeKey]))||[...keyGroup].some(k=>!frames.includes(k)))groupReset();
    const f=currentCamera();
    pins[0]=f.eye;pins[2]=f.aim;hold.value=f.wait;
    seek=null;paintKeys();
  }
  function paintKeys(){
    keyStrip.replaceChildren();rail.replaceChildren();
    frames.forEach((f,i)=>{
      const key=document.createElement('button'),dot=document.createElement('button'),rest=document.createElement('span');
      key.title='拖動調次序';dot.title='拖動改時間 · Shift 連選 · ⌘ 或 ⌘⌥ 逐粒加選／取消 · Delete 刪除';dot.className='keyDot';dot.textContent='◆';rest.className='rest';
      bindKey(key,i,false);bindKey(dot,i,true);
      keyStrip.append(key);rail.append(rest,dot);
    });
    paintChannels();refreshRail();
    const current=keyStrip.children[activeKey];
    if(current)keyStrip.scrollLeft=Math.max(0,current.offsetLeft+(current.offsetWidth-keyStrip.clientWidth)/2);
    $('addKey').disabled=cameraBlocked();
    dirty=true;
  }
  // BEGIN PostOfficeCam/flow.mjs
  // PostOfficeCam · time-based XYZ through keys. Coordinates are plain {x,y,z}.
  // Units are world units and seconds. Pass null for an endpoint without a neighbour.
  function flowPoint(prev,a,b,next,before,span,after,t,left,right,bounds=null) {
    const axes=['x','y','z'], width=.32, k=width/2;
    const delta=axes.map(axis=>b[axis]-a[axis]);
    // A shared *vector* in units/second keeps perpendicular moves connected.
    // The harmonic mean favours the slower leg. A near U-turn fades to rest.
    function join(p,q,r,dt0,dt1) {
      const zero=[0,0,0];
      if(!(dt0>1e-8&&dt1>1e-8))return zero;
      const u=axes.map(axis=>q[axis]-p[axis]),v=axes.map(axis=>r[axis]-q[axis]);
      const l=Math.hypot(...u),m=Math.hypot(...v);
      if(Math.min(l,m)<1e-8)return zero;
      const speed=Math.min(2/(dt0/l+dt1/m),1.35*Math.min(l/dt0,m/dt1));
      const tangent=u.map((x,i)=>.5*speed*(x/l+v[i]/m));
      // Both adjacent virtual control points must fit within the camera limits.
      // Limit the same tangent on both sides, never clip a frame in mid-flight.
      if(bounds)axes.forEach((axis,i)=>{
        const range=bounds[axis],z=q[axis];
        if(!range||z<range[0]||z>range[1])return;
        const lo=Math.max((range[0]-z)/(k*dt1),(z-range[1])/(k*dt0));
        const hi=Math.min((range[1]-z)/(k*dt1),(z-range[0])/(k*dt0));
        tangent[i]=Math.max(lo,Math.min(hi,tangent[i]));
      });
      return tangent;
    }
    const first=prev?join(prev,a,b,before,span).map(n=>n*span):delta.map(n=>n*left);
    const last=next?join(a,b,next,span,after).map(n=>n*span):delta.map(n=>n*right);
    // Integrate a smoothstep velocity ramp into and out of a steady cruise.
    // Speed and acceleration match at both joins, including unequal key times.
    function area(x) {
      const s=x/width;
      return s>=1?x-k:width*s*s*s*(1-.5*s);
    }
    const h=area(t),j=t<=1-width?0:t+area(1-t)-(1-k);
    const cruise=(h-j)/(1-width);
    const point={};
    axes.forEach((axis,i)=>{
      point[axis]=a[axis]+cruise*delta[i]+(t-h-k*cruise)*first[i]+(j-k*cruise)*last[i];
    });
    // The curve lies inside the hull of its four control points.
    const top=Math.max(a.y,b.y,a.y+k*first[1],b.y-k*last[1]);
    return {point,top};
  }

  // The optional crane lift must introduce neither velocity nor acceleration at a key.
  function flowLift(t,horizontal,headroom) {
    return Math.min(.48,.24*horizontal,Math.max(0,headroom))*(4*t*(1-t))**3;
  }
  // END PostOfficeCam/flow.mjs
  const cameraBounds={x:[-11.91,6.6],y:[.055,12],z:[-7.2,7.5]};
  // Integrate a smoothstep velocity ramp, with a short constant-speed middle.
  // Its first and last accelerations are zero, including at the two joins.
  function rampArea(t){
    const x=t/.4;
    return x>=1?t-.2:.4*x*x*x*(1-.5*x);
  }
  function cameraBlend(t,left,right){
    if(t<=0||t>=1||left===1&&right===1)return t;
    // One-sided ease joins a linear move at its original speed.
    if(left===0&&right===1)return t*t*t*(6+t*(3*t-8));
    if(left===1&&right===0){const u=1-t;return 1-u*u*u*(6+u*(3*u-8))}
    const cruise=(1-.2*(left+right))/.6;
    return t<=.5?left*t+(cruise-left)*rampArea(t)
      :1-right*(1-t)-(cruise-right)*rampArea(1-t);
  }
  // Match real velocity on both sides of a through key, even for unequal durations.
  // At a reversal or a hold this channel must come to rest to avoid overshoot.
  function throughRatio(slope,adjacent){
    return slope*adjacent>0?2*adjacent/(slope+adjacent):0;
  }
  function sample(t,source=null){
    const f=sampleCamera(t,source);
    const list=source?source.focusKeys:focusKeys;
    if(!list?.length||(source?source.trackFlags:trackFlags)?.camera?.off)return f;
    const now=t*(source?source.total:timeline());
    const j=list.findIndex(k=>k.at>now+1e-8);
    const a=j<0?list.at(-1):list[Math.max(0,j-1)],b=list[j];
    // A zero key switches depth of field off. Pull focus in optical power.
    if(j<=0||!a.value||!b.value)f.focus=a.value;
    else f.focus=1/T.MathUtils.lerp(1/a.value,1/b.value,cameraBlend((now-a.at)/(b.at-a.at),0,0));
    return f;
  }
  function sampleCamera(t,source=null){
    const total=source?source.total:timeline(),time=t*total;
    const list=source?source.keys:frames;
    if(!list.length)return copyPose(draftCamera);
    if((source?source.trackFlags:trackFlags)?.camera?.off)return {...copyPose(list[0]),i:0};
    let i=0;
    while(i<list.length-1&&list[i+1].at<=time+1e-8)i++;
    const a=list[i],b=list[i+1]||a;
    const span=b.at-a.at-a.wait;
    if(span<1e-8||time<=a.at+a.wait)return {...copyPose(a),i};
    const v=T.MathUtils.clamp((time-a.at-a.wait)/span,0,1);
    const start=a.keyEase??'both',end=b.keyEase??'both';
    const left=+(start==='in'||start==='linear'),right=+(end==='out'||end==='linear');
    const prev=start==='flow'&&!a.wait?list[i-1]:null;
    const next=end==='flow'&&!b.wait?list[i+2]:null;
    const before=prev?a.at-prev.at-prev.wait:0,after=next?next.at-b.at-b.wait:0;
    const u=cameraBlend(v,left,right);
    function mix(read){
      const x=read(a),y=read(b);
      if(x===y)return x;
      if(!prev&&!next)return T.MathUtils.lerp(x,y,u);
      const slope=(y-x)/span;
      const l=before>1e-8?throughRatio(slope,(x-read(prev))/before):left;
      const r=after>1e-8?throughRatio(slope,(read(next)-y)/after):right;
      return T.MathUtils.lerp(x,y,cameraBlend(v,l,r));
    }
    const vector=k=>new T.Vector3(mix(f=>f[k].x),mix(f=>f[k].y),mix(f=>f[k].z));
    // Share a single spatial tangent across a change of axis. Scalar lens
    // channels keep their monotone interpolation and independent focus track.
    const through=!!(prev||next);
    const path=(read,bounds)=>flowPoint(prev&&read(prev),read(a),read(b),next&&read(next),
      before,span,after,v,left,right,bounds);
    const motion=through?path(k=>k.eye,cameraBounds):null;
    const eye=motion?new T.Vector3().copy(motion.point):vector('eye');
    const aim=through?new T.Vector3().copy(path(k=>k.aim).point):vector('aim');
    if((source?.rig??rig.value)==='crane'){
      const distance=Math.hypot(a.eye.x-b.eye.x,a.eye.z-b.eye.z);
      eye.y+=through?flowLift(v,distance,12-motion.top):
        Math.min(.48,.24*distance,Math.max(0,12-Math.max(a.eye.y,b.eye.y)))*Math.sin(Math.PI*u);
    }
    const f={eye,aim,i,keyEase:start,aperture:mix(k=>k.aperture??2.8),
      focus:a.focus&&b.focus?mix(k=>k.focus||0):a.focus,bank:mix(k=>k.bank),mm:mix(k=>k.mm),manual:false};
    if(a.manual||b.manual){
      const r=mix(k=>k.eye.distanceTo(k.aim));
      f.manual=true;
      if(through){
        const turn=path(k=>{const [x,y]=angles(k);return {x,y,z:0}}).point;
        f.yaw=turn.x;f.pitch=turn.y;
      }else{
        f.yaw=mix(k=>angles(k)[0]);f.pitch=mix(k=>angles(k)[1]);
      }
      aim.copy(anglePoint(eye,f.yaw,f.pitch,Math.max(.01,r)));
    }
    return f;
  }
  function applyShotMovement(cam,t,total,opts,list){
    if(!opts)return;
    const base={x:cam.position.x,y:cam.position.y,z:cam.position.z,pan:-cam.rotation.y,tilt:cam.rotation.x};
    const p=moveShot(base,opts,t,total,opts.bend?list.map(k=>({...k.eye,at:k.at,wait:k.wait})):[]);
    cam.position.set(p.x,p.y,p.z);cam.rotation.set(p.tilt,-p.pan,cam.rotation.z,'YXZ');cam.updateMatrixWorld()
  }
  function previewPose(t){
    const f=recalledFrame?.lens??sample(t);
    if(takeMotion&&!live){
      const o=takeMotion,[yaw,pitch]=angles(f);
      f.eye.add(o.offset);f.aim.add(o.offset);
      if(o.pan||o.tilt)aimAngles(f,yaw+o.pan,pitch+o.tilt);
      for(const k of ['mm','focus','aperture'])if(o[k]!=null)f[k]=o[k];
      if(!o.path.length||step*seconds-o.path.at(-1).at>=.099||step===1)
        o.path.push({...copyPose(f),at:step*seconds,wait:0,keyEase:'linear'});
    }
    const [p,h]=angles(f);
    cineCam.userData.aperture=f.aperture??2.8;cineCam.userData.focus=f.focus||0;cineCam.position.copy(f.eye);filmTarget.copy(f.aim);
    const rad=Math.PI/180;
    cineCam.rotation.set(h*rad,-p*rad,-f.bank*rad,'YXZ');
    applyShotMovement(cineCam,t*timeline(),timeline(),shotMove,frames);
    setupLens(f.mm);displayAngles(f);updateChannels(f);
  }
  $('addKey').onclick=()=>{
    if(playing||cameraBlocked())return;groupReset();if(selectedEvent)arm(null);
    if(!frames.length){
      const u=seek??0;
      frames.push({...copyPose(draftCamera),u,at:u*motionTime(),keyEase:'flow'});
      activeKey=0;syncFrame();pinSelect(0);return;
    }
    if(seek!==null&&keyAt(positionTime())<0){insertHere();return}
    const previous=seek===null?activeKey:keyAt(positionTime());
    const f=frames[previous];
    activeKey=previous+1;
    let u;
    if(activeKey===frames.length){
      const old=motionTime();
      if((1-f.u)*old<.04){
        const extra=Math.min(2,3600-old);
        if(extra<.04){activeKey=previous;return}
        setTravel(frames.map(v=>v.u*old),old+extra);
      }
      u=1;
    }else{
      const next=currentCamera(),span=(next.u-f.u)*motionTime();
      if(span<.08){activeKey=previous;camMessage.textContent='請先拉開兩幀嘅時間。';return}
      const at=seek===null?-1:(seek*timeline()-f.at-f.wait);
      u=f.u+(at>=.04&&at<=span-.04?at:span/2)/motionTime();
    }
    frames.splice(activeKey,0,{...f,u,eye:f.eye.clone(),aim:f.aim.clone(),wait:0,keyEase:'flow'});
    syncFrame();pinSelect(0);
  };
  $('removeKey').onclick=()=>deleteFrame(keyAt(positionTime()));
  function deleteFrame(hit){
    if(cameraBlocked()||playing||countdown||reelBusy||(!frames[hit]&&!keyGroup.size))return;
    checkpoint();
    const total=timeline(),fraction=positionTime()/total;
    const remove=keyGroup.size?new Set(keyGroup):new Set([frames[hit]]);
    const first=frames.findIndex(f=>remove.has(f)),last=currentCamera();
    frames=frames.filter(f=>!remove.has(f));groupReset();
    if(!frames.length)draftCamera={...copyPose(last),at:0,u:0,wait:0};
    let holds=0;
    const times=frames.map(f=>{const t=f.at-holds;holds+=f.wait;return t});
    setTravel(times,total-holds);
    activeKey=Math.max(0,first-1);
    syncFrame();pinSelect(0);seekTo(fraction);saveProject();checkpoint();
  }
  hold.onchange=()=>{if(cameraBlocked())return;currentCamera().wait=T.MathUtils.clamp(Number(hold.value)||0,0,30);syncFrame()};
  let lastTravel=6;
  function syncTotal(){
    const total=$('totalSeconds'),holds=timeline()-motionTime();
    lastTravel=motionTime();
    total.min=+(holds+1).toFixed(3);total.max=+(holds+3600).toFixed(3);
    if(document.activeElement!==total)total.value=+(motionTime()+holds).toFixed(3);
    total.disabled=playing;
  }
  $('totalSeconds').onkeydown=e=>{if(e.key==='Enter')e.target.blur()};
  function resizeTimeline(value,includesHolds){
    const holds=frames.reduce((n,f)=>n+f.wait,0);
    const times=frames.map(f=>f.u*lastTravel),head=seek===null?null:seek*(lastTravel+holds);
    const floor=Math.max(1,times.at(-1)||0,(focusKeys.at(-1)?.at||0)-holds,...events.map(e=>e.end-holds),...lightClips.map(c=>c.end-holds));
    const requested=value-(includesHolds?holds:0);
    const travel=T.MathUtils.clamp(requested,floor,3600);
    if(requested<floor-.001)notifyShot('已保留最後一幀同角色事件嘅時間');
    setTravel(times,travel);
    if(head!=null)seek=Math.min(1,head/(travel+holds));
    $('totalSeconds').value=+(travel+holds).toFixed(3);
    paintKeys();syncTotal();
  }
  $('totalSeconds').onchange=e=>resizeTimeline(+e.target.value,true);
  $('duration').onchange=e=>resizeTimeline(+e.target.value,false);
  let startFraction=0,originTime=0,previewRate=1;
  const nextRate=(sign,rate)=>sign*(sign===Math.sign(rate)?Math.min(4,Math.abs(rate)*2):1);
  const rateLabel=rate=>(rate<0?'◀ ':'▶ ')+Math.abs(rate)+'×';
  function shuttle(sign){
    if(!sign){
      if(playing)$('rehearse').click();
      else runShot(false,1,true);
      return;
    }
    if(live){notifyShot('請先切換到路軌預覽');return}
    if(!playing){runShot(false,sign,true);return}
    const t=playFraction();
    previewRate=nextRate(sign,previewRate);
    originTime=0;seconds=timeline();startFraction=step=t;elapsed=performance.now();
    dirty=true;
  }
  function playFraction(t=step){return (originTime+t*seconds)/timeline()}
  function showTime(t){
    const total=timeline(),now=t*total;
    const code=(v)=>Math.floor(v/60)+'.'+String(Math.floor(v)%60).padStart(2,'0')+'.'+String(Math.floor(v*30+.0001)%30).padStart(2,'0');
    $('clockTime').textContent=code(now)+' / '+code(total);
    scrub.value=Math.round(t*10000);
    scrub.setAttribute('aria-valuetext',now.toFixed(2)+' 秒');
    const hit=keyAt(now);
    focusControls(now,total);
    rangeView(total);
    hold.disabled=playing||!frames.length;seg.disabled=playing||frames.length<2;
    easeMenu.disabled=playing||!frames.length||!!selectedEvent;
    easeMenu.value=frames[activeKey]?.keyEase??'both';
    easeMenu.title=frames.length?(keyGroup.size>1?keyGroup.size+' 粒關鍵幀':'K'+(activeKey+1))+' · 慢入減速到達，慢出柔和起步，順滑通過會連接橫移同升降，停留設 0 秒即可連續運鏡':'請先加關鍵幀';
    rows.style.setProperty('--play',100*t+'%');
    $('keyToggle').textContent=hit<0?'◇ 加幀  =':'◆ 刪幀  −';
    syncClipboard();
    $('removeKey').disabled=playing||(hit<0&&!keyGroup.size);
    $('addKey').disabled=playing||!!countdown||cameraBlocked();
    $('keyToggle').disabled=playing;
    if(cameraBlocked()){
      for(const el of [seg,hold,easeMenu,$('removeKey'),$('addKey'),$('keyToggle')])el.disabled=true;
    }
    $('prevKey').disabled=!!rec||live||now<=1e-7;
    $('nextKey').disabled=!!rec||live||now>=total-1e-7;
    for(let i=0;i<frames.length;i++){
      const selected=String(groupHas(i));
      rail.children[2*i+1]?.setAttribute('aria-pressed',selected);
      keyStrip.children[i]?.setAttribute('aria-pressed',selected);
      if(!rows.hidden||!playing)for(const line of lanes){
        const dot=line.children[i];
        if(dot){dot.style.left=100*frames[i].at/total+'%';dot.setAttribute('aria-pressed',selected)}
      }
    }
    $('keyTools').style.setProperty('--play',100*t+'%');
    rail.style.setProperty('--head',(100*t)+'%');
    scrub.style.setProperty('--progress',(100*t)+'%');
  }
  function magnet(raw,unit,omit=[],offsets=[0],head=null,fallback=raw){
    const targets=[0,inTime,outTime,timeline(),head];
    for(const o of [...frames,...focusKeys,...lightClips,...events]){
      if(omit.includes(o))continue;
      const t=o.at??o.start;
      targets.push(t,o.end??(t+(o.wait||0)));
    }
    return snapTime(raw,targets,unit,offsets,fallback);
  }
  function magneticSeek(fraction,width){
    const total=timeline();
    seekTo(magnet(fraction*total,total/Math.max(1,width))/total);
  }
  function seekTo(value){
    if(rec||live)return;
    releaseFrame();
    if(playing)stopShot();
    seek=T.MathUtils.clamp(value,0,1);
    syncStagedPose(seek*timeline());
    // Scrubbing never selects, reorders or inserts keys.
    showTime(seek);
    $('timecode').textContent=(timeline()*seek).toFixed(2)+' s';
    $('rehearse').textContent=seek>0&&seek<1?'▶ 繼續':'▶ 預覽';
    dirty=true;
  }
  scrub.oninput=()=>magneticSeek(+scrub.value/10000,scrub.getBoundingClientRect().width);
  scrub.onpointerdown=()=>{if(playing&&!rec&&!live)seekTo(playFraction())};
  $('goFirst').onclick=()=>seekTo(0);
  for(const [id,k] of [['prevFrame',-1],['nextFrame',1]]){
    $(id).onclick=()=>seekTo((playing?playFraction():(seek??currentCamera().at/timeline()))+k/(timeline()*30));
  }
  function freezeKeys(frozen){
    $('newProject').disabled=$('loadProject').disabled=$('appendShot').disabled=frozen;
    for(const e of $('keyTools').querySelectorAll('button,input')){
      if(['scrub','goFirst','prevFrame','nextFrame','prevKey','nextKey','trackToggle'].includes(e.id))e.disabled=frozen&&!!rec;
      else e.disabled=frozen;
    }
    $('trackToggle').disabled=false;
    if(!frozen)paintKeys();
  }
  // Test actual near surfaces, never hide an entire furniture group by its centre.
  const closeRay=new T.Raycaster(),lensBox=new T.Box3(),probe=new T.Vector2();
  function lensMask(cam){
    cam.updateMatrixWorld(true);
    const candidates=[],masked=corridorMask(cam.position);
    geometry.updateMatrixWorld();
    geometry.traverseVisible(m=>{
      if(!m.isMesh||wallParts.has(m.parent)||m.material.transparent||/^(FM1 floor|Patterned original stall floor|Market passage floor)/.test(m.parent.name))return;
      if(!m.geometry.boundingBox)m.geometry.computeBoundingBox();
      if(lensBox.copy(m.geometry.boundingBox).applyMatrix4(m.matrixWorld).distanceToPoint(cam.position)<.17)candidates.push(m);
    });
    if(candidates.length){
      closeRay.near=cam.near;closeRay.far=.17;
      const count=new Map();
      for(const y of [-.72,-.23,.23,.72])for(const x of [-.8,-.4,0,.4,.8]){
        closeRay.setFromCamera(probe.set(x,y),cam);
        const set=new Set(closeRay.intersectObjects(candidates,false).map(h=>h.object));
        for(const m of set)count.set(m,(count.get(m)||0)+1);
      }
      for(const [m,n] of count)if(n>=8)masked.push(m);
    }
    // Only skip a person if the optical centre has entered their head or torso.
    for(const p of cast){
      if(!p.rig||!p.rig.visual.visible||Math.hypot(cam.position.x-p.rig.visual.position.x,cam.position.z-p.rig.visual.position.z)>.36)continue;
      const {visual,body}=p.rig;
      for(const [bone,offset,width,height,depth] of body){
        const v=bone.worldToLocal(cam.position.clone());
        if((v.x/width)**2+((v.y-offset)/height)**2+(v.z/depth)**2<1){masked.push(visual);break}
      }
    }
    return masked;
  }
  const focusRay=new T.Raycaster();
  function focusAt(cam){
    cam.updateMatrixWorld(true);
    const skip=new Set(cam===cineCam?lensMask(cam):[]);
    focusRay.setFromCamera(probe.set(0,0),cam);focusRay.near=.09;focusRay.far=25;
    const targets=[];
    scene.traverseVisible(o=>{if(o.isMesh&&!skip.has(o)&&!o.material.transparent&&o!==indicator)targets.push(o)});
    const hit=focusRay.intersectObjects(targets,false).find(h=>{
      for(let m=h.object;m;m=m.parent)if(skip.has(m))return false;
      return true;
    });
    return hit?.distance||5;
  }
  // FM1 high-quality rendering. Keep the normal path free of extra render passes.
  let filmLook=false,daylight,sky,shadowKey,dust,mirrorRT;
  const baseEnvironment=scene.environment,baseBackground=scene.background;
  const mirrorCam=new T.PerspectiveCamera(),floorLevel=-.249;
  const quality=[$('filmWalk'),$('filmCam')],historyByCam=new WeakMap();
  let qualityRevision=0,lastDust=0;
  function createSky(){
    // Procedural floating-point equirectangular radiance map. The two
    // brightest lobes are the sun above the street and the shop softbox.
    const w=512,h=256,data=new Uint16Array(w*h*4);
    for(let j=0,i=0;j<h;j++){
      const lat=(j/h-.5)*Math.PI,y=Math.sin(lat),r=Math.cos(lat);
      for(let x=0;x<w;x++){
        const phi=(x/w-.5)*Math.PI*2,a=r*Math.cos(phi),z=r*Math.sin(phi);
        const sun=Math.pow(Math.max(0,a*.36+y*.8-z*.48),560);
        const haze=Math.exp(-Math.abs(y)*3),skyward=Math.max(0,y);
        const light=22*sun+(y>.85&&Math.abs(z)<.042&&Math.abs(a)<.49?3.6:0);
        const rgb=[.095+.27*haze+.14*skyward+light,.083+.31*haze+.25*skyward+.96*light,.067+.36*haze+.45*skyward+.87*light,1];
        for(const chan of rgb)data[i++]=T.DataUtils.toHalfFloat(chan);
      }
    }
    const tex=new T.DataTexture(data,w,h,T.RGBAFormat,T.HalfFloatType);
    tex.mapping=T.EquirectangularReflectionMapping;tex.magFilter=tex.minFilter=T.LinearFilter;
    tex.needsUpdate=true;
    const gen=new T.PMREMGenerator(renderer);
    daylight=gen.fromEquirectangular(tex);gen.dispose();sky=tex;
  }
  function prepareQuality(){
    createSky();
    shadowKey=new T.DirectionalLight(0xffefd9,.76);
    shadowKey.position.set(-.5,8,-1.6);shadowKey.target.position.set(-2.5,0,.4);
    Object.assign(shadowKey.shadow.camera,{left:-9,right:9,top:6,bottom:-6,near:.1,far:18});
    shadowKey.shadow.camera.updateProjectionMatrix();
    shadowKey.shadow.mapSize.setScalar(mobile||cpu?1024:2048);
    shadowKey.shadow.bias=-.00028;shadowKey.shadow.normalBias=.009;
    shadowKey.castShadow=true;scene.add(shadowKey,shadowKey.target);
    renderer.shadowMap.type=T.PCFSoftShadowMap;
    geometry.traverse(o=>{
      if(!o.isMesh)return;
      o.receiveShadow=/tile|floor|concrete|pavement|masonry/i.test(o.material.name);
      if(/table|chair|stool|freezer|cabinet|rail|counter/i.test(o.parent.name)&&!o.material.transparent)o.castShadow=true;
    });
    for(const o of scene.children)if(o.name.startsWith('Market · '))o.traverse(m=>{
      if(m.isMesh){m.castShadow=!m.material.transparent;m.receiveShadow=true}
    });
    const verts=[],count=mobile?80:200;
    for(let i=0;i<count;i++)verts.push(14*Math.sin(i*31.83)-2,2.9*(i+.5)/count-.21,3.5*Math.cos(i*7.337)-.45);
    const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(verts,3));
    dust=new T.Points(g,new T.ShaderMaterial({
      uniforms:{clock:{value:0}},transparent:true,depthWrite:false,blending:T.AdditiveBlending,
      vertexShader:`uniform float clock;varying float glow;
        void main(){
          vec3 p=position+.085*vec3(sin(clock+position.x),sin(clock*.6+position.z),cos(clock*.5+position.x));
          vec4 eye=modelViewMatrix*vec4(p,1.);
          glow=smoothstep(.18,1.,-eye.z)*(1.-smoothstep(2.,6.,-eye.z));
          gl_Position=projectionMatrix*eye;gl_PointSize=clamp(3./max(.2,-eye.z),1.,4.);
        }`,
      fragmentShader:`varying float glow;void main(){
        gl_FragColor=vec4(1.,.91,.70,glow*.22*(1.-smoothstep(.05,.5,length(gl_PointCoord-.5))));
      }`
    }));
    dust.raycast=()=>{};scene.add(dust);
    mirrorRT=new T.WebGLRenderTarget(mobile?256:512,mobile?144:288);
  }
  function useQuality(on){
    if(on&&!sky)prepareQuality();
    filmLook=on;skinTransmission.value=Number(on);qualityRevision++;
    scene.environment=on?daylight.texture:baseEnvironment;
    scene.background=on?sky:baseBackground;
    renderer.shadowMap.enabled=on;
    if(shadowKey)shadowKey.visible=dust.visible=on;
    for(const b of quality)b.setAttribute('aria-pressed',String(on));
    if(!on&&focusRT)focusRT.setSize(1,1);
    dirty=true;
  }
  for(const b of quality)b.onclick=()=>useQuality(!filmLook);
  // Mirror the view across the corridor tiles. Mirror X in camera space
  // too so winding stays unchanged. Clip geometry below the physical floor.
  const flipX=new T.Matrix4().makeScale(-1,1,1);
  const flipY=new T.Matrix4().makeScale(1,-1,1).setPosition(0,2*floorLevel,0);
  function reflectFloor(cam){
    mirrorCam.matrixAutoUpdate=false;
    mirrorCam.matrix.multiplyMatrices(flipY,cam.matrixWorld).multiply(flipX);
    mirrorCam.matrix.decompose(mirrorCam.position,mirrorCam.quaternion,mirrorCam.scale);
    mirrorCam.updateMatrixWorld(true);
    mirrorCam.projectionMatrix.copy(cam.projectionMatrix);
    const clip=new T.Plane(new T.Vector3(0,1,0),-floorLevel-.004).applyMatrix4(mirrorCam.matrixWorldInverse);
    const p=new T.Vector4(...clip.normal.toArray(),clip.constant),e=mirrorCam.projectionMatrix.elements;
    const q=new T.Vector4((Math.sign(p.x)+e[8])/e[0],(Math.sign(p.y)+e[9])/e[5],-1,(1+e[10])/e[14]);
    if(p.dot(q)<=.0001)return false;
    p.multiplyScalar(2/p.dot(q));e[2]=p.x;e[6]=p.y;e[10]=p.z+1;e[14]=p.w;
    mirrorCam.projectionMatrixInverse.copy(mirrorCam.projectionMatrix).invert();
    const update=renderer.shadowMap.autoUpdate;
    try{
      renderer.shadowMap.autoUpdate=false;
      renderer.setRenderTarget(mirrorRT);renderer.render(scene,mirrorCam);
    }finally{renderer.shadowMap.autoUpdate=update}
    return true;
  }
  function updateQuality(cam,u,w,h){
    u.fx.value=filmLook?1:0;
    if(!filmLook)return;
    const now=performance.now(),active=(displayedLight||lighting).main;
    cam.updateMatrixWorld();
    const view=new T.Matrix4().multiplyMatrices(cam.projectionMatrix,cam.matrixWorldInverse);
    const prev=historyByCam.get(cam),elapsed=now-(prev?.now||0);
    const continuous=prev&&prev.rev===qualityRevision&&elapsed<170&&prev.pos.distanceTo(cam.position)<.5&&
      cam.quaternion.angleTo(prev.rot)<.32&&Math.abs(prev.fov-cam.fov)<4;
    u.invView.value.copy(view).invert();u.eye.value.copy(cam.position);
    u.lastView.value.copy(continuous?prev.view:view);
    u.shutter.value=continuous?Math.min(1,12/Math.max(1,elapsed)*(studioOn?60/(cam.userData.shutter||shutterSpeed):1)):0;
    u.lightLevel.value=active?1:.24;
    u.pixel.value.set(1/w,1/h);
    if(u.shutter.value>0&&(prev.pos.distanceToSquared(cam.position)>.000001||cam.quaternion.angleTo(prev.rot)>.0001)){
      // Resolve the last moving frame when input stops on a demand-rendered view.
      requestAnimationFrame(()=>{if(filmLook&&!reelBusy)dirty=true});
    }
    historyByCam.set(cam,{now,view,pos:cam.position.clone(),rot:cam.quaternion.clone(),rev:qualityRevision,fov:cam.fov});
    u.mirrorTex.value=mirrorRT.texture;
    u.mirrorOn.value=cam.position.y>floorLevel+.015&&cam.position.z>-.6&&reflectFloor(cam)?1:0;
  }

  let focusRT=null,focusQuad=null;
  const flatCam=new T.OrthographicCamera(-1,1,1,-1,0,1),post=new T.Scene();
  function renderFocused(cam,distance){
    if((!filmLook&&!distance)||!renderer.capabilities.isWebGL2){renderer.render(scene,cam);return}
    const viewport=renderer.getViewport(new T.Vector4()),scale=renderer.getPixelRatio();
    const w=Math.max(1,Math.round(viewport.z*scale)),h=Math.max(1,Math.round(viewport.w*scale));
    if(!focusRT){
      focusRT=new T.WebGLRenderTarget(w,h,{type:ctx.getExtension('EXT_color_buffer_float')?T.HalfFloatType:T.UnsignedByteType});
      focusRT.depthTexture=new T.DepthTexture(w,h,T.UnsignedIntType);
      const mat=new T.ShaderMaterial({
        uniforms:{fx:{value:0},pixel:{value:new T.Vector2()},eye:{value:new T.Vector3()},
          invView:{value:new T.Matrix4()},lastView:{value:new T.Matrix4()},lightLevel:{value:1},
          mirrorTex:{value:null},mirrorOn:{value:0},shutter:{value:0},img:{value:focusRT.texture},depthTex:{value:focusRT.depthTexture},lens:{value:new T.Vector4()},px:{value:new T.Vector2()}},
        vertexShader:'varying vec2 v;void main(){v=uv;gl_Position=vec4(position.xy,0.,1.);}',
        fragmentShader:`
          varying vec2 v;
          uniform sampler2D img,depthTex;
          uniform vec4 lens;
          uniform vec2 px;
          float metric(vec2 q){
            float d=texture2D(depthTex,q).x;
            return lens.x*lens.y/(lens.y-d*(lens.y-lens.x));
          }
          uniform float fx,shutter,mirrorOn,lightLevel;
          uniform vec2 pixel;
          uniform mat4 invView,lastView;
          uniform vec3 eye;
          uniform sampler2D mirrorTex;
          vec3 develop(vec3 color,float z){
            float raw=texture2D(depthTex,v).r;
            vec4 world=invView*vec4(v*2.-1.,raw*2.-1.,1.);
            vec3 at=world.xyz/world.w;
            // Blend across high-contrast edges only, to soften thin spokes
            // without blurring the printed lettering on the cartons.
            if(lens.w==0.){
              vec3 lt=texture2D(img,v-vec2(pixel.x,0.)).rgb;
              vec3 rt=texture2D(img,v+vec2(pixel.x,0.)).rgb;
              vec3 up=texture2D(img,v+vec2(0.,pixel.y)).rgb;
              vec3 dn=texture2D(img,v-vec2(0.,pixel.y)).rgb;
              vec3 lum=vec3(.2126,.7152,.0722);
              vec2 grad=vec2(dot(rt-lt,lum),dot(up-dn,lum));
              float strength=length(grad);
              if(strength>.085){
                vec2 tangent=vec2(-grad.y,grad.x)*(.86/strength)*pixel;
                vec3 blend=(texture2D(img,v-tangent).rgb+texture2D(img,v+tangent).rgb)*.5;
                color=mix(color,blend,.54*smoothstep(.085,.35,strength));
              }
            }
            // Low-gloss planar reflection, only at the corridor floor height.
            if(mirrorOn>.5&&abs(at.y+.249)<.0025&&at.z>.024&&at.z<2.94&&abs(at.x)<8.21){
              vec2 m=vec2(1.-v.x,v.y);
              float grazing=1.-abs(normalize(eye-at).y);
              vec2 span=vec2(.0018,.0045);
              vec3 refl=texture2D(mirrorTex,m).rgb;
              refl+=texture2D(mirrorTex,m+span).rgb+texture2D(mirrorTex,m-span).rgb;
              refl+=texture2D(mirrorTex,m+vec2(span.x,-span.y)).rgb+texture2D(mirrorTex,m+vec2(-span.x,span.y)).rgb;
              color=mix(color,refl*.2,.046+.16*grazing*grazing);
            }
            if(raw<.99999){
              // Short depth-aware ambient occlusion kernel.
              float shade=0.;
              vec2 axis=vec2(1.,0.);
              for(int i=0;i<8;i++){
                axis=mat2(-.73737,.67549,-.67549,-.73737)*axis;
                float s=z-metric(v+axis*pixel*clamp((3.+float(i)*1.7)/z,1.,20.));
                shade+=smoothstep(.003,.043,s)*(1.-smoothstep(.06,.20,s));
              }
              color*=1.-.025*shade;
            }
            if(shutter>0.){
              vec4 last=lastView*vec4(at,1.);
              vec2 delta=(last.xy/max(last.w,.01)*.5+.5-v)*shutter;
              float pixels=length(delta/pixel);
              if(pixels>.65){
                delta*=min(1.,13./pixels);
                float weight=2.;vec3 sum=color*weight;
                for(int i=1;i<=5;i++){
                  vec2 tap=v+delta*(float(i)/5.);
                  float a=1.-smoothstep(.04,.24,abs(metric(tap)-z)/z);
                  sum+=texture2D(img,tap).rgb*a;weight+=a;
                }
                color=sum/weight;
              }
            }
            // Integrate scattering through the two pools of overhead light.
            vec3 ray=at-eye;
            float span=min(9.,length(ray)),mist=0.;
            vec3 stepRay=normalize(ray)*span/12.;
            float jitter=fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.00583))));
            for(int i=0;i<12;i++){
              vec3 p=eye+(float(i)+jitter)*stepRay;
              float d=2.8-p.y;
              vec2 offset=p.xz-vec2(-5.99,1.43);
              float radius=.21+.26*max(0.,d);
              float beam=1.-smoothstep(.0,radius,length(offset));
              beam+=1.-smoothstep(.0,radius,length(p.xz-vec2(0.,1.38)));
              mist+=beam*smoothstep(0.,.27,d)/(1.+d*d*.6);
            }
            color+=vec3(.88,.93,1.)*(mist*span*.005)*lightLevel;
            // Gentle split tone in linear light before ACES and output conversion.
            float l=dot(color,vec3(.2126,.7152,.0722));
            color=mix(vec3(l),color,1.045)*mix(vec3(.955,1.,1.049),vec3(1.056,1.008,.968),smoothstep(.04,1.25,l));
            return color*(1.-.07*dot(v-.5,v-.5))+.019*exp(-4.*l)*lightLevel;
          }

          void main(){
            float z=metric(v);
            float radius=min(13.,abs(1./max(.15,z)-1./lens.z)*lens.w);
            vec3 c=texture2D(img,v).rgb;
            float total=1.;
            if(radius>.35){
              vec2 dir=vec2(.0,1.);
              for(int i=0;i<22;++i){
                dir=mat2(-.73737,.67549,-.67549,-.73737)*dir;
                vec2 uv=v+dir*px*radius*sqrt((float(i)+.5)/22.);
                float s=metric(uv);
                float weight=smoothstep(.42,.91,s/z);
                c+=texture2D(img,uv).rgb*weight;total+=weight;
              }
            }
            c/=total;
            if(fx>.5)c=develop(c,z);
            gl_FragColor=vec4(c,1.);
            #include <tonemapping_fragment>
            #include <colorspace_fragment>
          }`,depthWrite:false,depthTest:false
      });
      focusQuad=new T.Mesh(new T.PlaneGeometry(2,2),mat);focusQuad.frustumCulled=false;post.add(focusQuad);
    }
    focusRT.setSize(w,h);
    const u=focusQuad.material.uniforms;
    u.lens.value.set(cam.near,cam.far,distance||1,Number(!!distance)*Math.min(45,5.7/Math.tan(cam.fov*Math.PI/360))*2.8/(cam.userData.aperture||2.8));
    u.px.value.set(h/(720*w),1/720);
    try{
      if(filmLook){
        shadowKey.intensity=(displayedLight||lighting).main?.76:.18;
        dust.material.uniforms.clock.value=performance.now()*.00048;
      }
      renderer.setRenderTarget(focusRT);renderer.render(scene,cam);
      updateQuality(cam,u,w,h);
    }
    finally{renderer.setRenderTarget(null);renderer.setViewport(viewport)}
    renderer.render(post,flatCam);
  }
  function renderCamera(cam){
    const masked=lensMask(cam);
    try{for(const m of masked)m.visible=false;renderFocused(cam,cam.userData.focus)}
    finally{for(const m of masked)m.visible=true}
  }
  const focusLane=$('focusLane');
  function focusControls(now,total){
    const hit=focusKeys.some(k=>Math.abs(now-k.at)<tolerance);
    const disabled=playing||!!countdown||reelBusy||cameraBlocked();
    $('focusKey').disabled=$('focusSwitch').disabled=disabled;
    $('focusKey').textContent=hit?'◆ 刪除對焦幀':'◇ 只加對焦幀';
    $('focusSwitch').textContent=hit?'◆ 對焦 −':'◇ 對焦 +';
    focusLane.hidden=!focusKeys.length;
    while(focusLane.children.length>focusKeys.length+1)focusLane.lastChild.remove();
    focusKeys.forEach((k,i)=>{
      let dot=focusLane.children[i+1];
      if(!dot){
        dot=document.createElement('button');dot.className='keyDot';dot.textContent='◆';
        focusLane.append(dot);
      }
      dot.focusPoint=k;dot.style.left=100*k.at/total+'%';
      dot.title='對焦 · '+k.at.toFixed(2)+' s · '+(k.value?k.value.toFixed(2)+' m':'關閉');
      dot.setAttribute('aria-label',dot.title);
      dot.setAttribute('aria-pressed',String(focusSelection.has(k)));
      dot.disabled=disabled;
    });
  }
  function writeFocus(value,toggle=false){
    if(playing||rec||cameraBlocked()||countdown||reelBusy)return;
    releaseFrame();groupReset();noCameraSelection=true;
    const at=positionTime(),hit=focusKeys.find(k=>Math.abs(at-k.at)<tolerance);
    focusSelection.clear();
    if(hit&&toggle)focusKeys.splice(focusKeys.indexOf(hit),1);
    else{
      const k=hit||{at};k.value=value;
      if(!hit){focusKeys.push(k);focusKeys.sort((a,b)=>a.at-b.at)}
      focusSelection.add(k);
    }
    showTime(at/timeline());dirty=true;
  }
  $('focusKey').onclick=$('focusSwitch').onclick=()=>{
    writeFocus(cineCam.userData.focus||focusAt(cineCam),true);saveProject();
  };
  let pulling=null;
  focusLane.onpointerdown=e=>{
    if(e.button!==0||playing||countdown||reelBusy||cameraBlocked()||e.target===$('focusSwitch'))return;
    e.preventDefault();
    const point=e.target.focusPoint,bounds=focusLane.getBoundingClientRect(),total=timeline();
    if(!point){focusSelection.clear();magneticSeek((e.clientX-bounds.left)/bounds.width,bounds.width);return}
    if(!e.metaKey&&!e.ctrlKey){groupReset();noCameraSelection=true}
    if(e.metaKey||e.ctrlKey){
      if(focusSelection.has(point)){focusSelection.delete(point);focusControls(positionTime(),total);return}
    }else if(!focusSelection.has(point))focusSelection.clear();
    focusSelection.add(point);
    pulling={id:e.pointerId,head:positionTime(),x:e.clientX,scale:total/bounds.width,point,times:focusKeys.map(k=>k.at),total};
    focusLane.setPointerCapture(e.pointerId);
    seekTo(point.at/total);
  };
  focusLane.onpointermove=e=>{
    if(!pulling||pulling.id!==e.pointerId||cameraBlocked())return;
    const {times,x,total,scale,point}=pulling;
    let lo=-Infinity,hi=Infinity;
    focusKeys.forEach((k,i)=>{
      if(!focusSelection.has(k))return;
      if(!focusSelection.has(focusKeys[i-1]))lo=Math.max(lo,(i?times[i-1]+1/30:0)-times[i]);
      if(!focusSelection.has(focusKeys[i+1]))hi=Math.min(hi,(i+1<times.length?times[i+1]-1/30:total)-times[i]);
    });
    const raw=(e.clientX-x)*scale,group=[...focusSelection];
    const delta=T.MathUtils.clamp(magnet(raw,scale,group,group.map(k=>times[focusKeys.indexOf(k)]),pulling.head,Math.round(raw*30)/30),Math.min(lo,0),Math.max(hi,0));
    focusKeys.forEach((k,i)=>{if(focusSelection.has(k))k.at=times[i]+delta});
    seekTo(point.at/total);
  };
  focusLane.onlostpointercapture=()=>{pulling=null};
  window.addEventListener('pointerdown',e=>{
    if(focusSelection.size&&!e.target.closest?.('#focusLane,#focusGuide')){
      focusSelection.clear();if(studioOn)focusControls(positionTime(),timeline());
    }
  },true);
  const focusGuide=$('focusGuide');
  function readFocus(cam){
    if(!focusGuide.open)return;
    const {focus,aperture=2.8}=cam.userData;
    $('focusValue').textContent=focus?focus.toFixed(2)+' m':'未開啟';
    $('focusDistance').value=focus||5;
    $('irisValue').textContent='f/'+aperture.toFixed(1);
    $('focusIris').value=aperture;
  }
  function sizeGuide(){
    focusGuide.style.setProperty('--guideHeight',Math.max(65,focusGuide.parentElement.clientHeight-focusGuide.offsetTop-46)+'px');
  }
  focusGuide.ontoggle=()=>{if(focusGuide.open){sizeGuide();readFocus(studioOn?cineCam:camera)}};
  new ResizeObserver(()=>{if(focusGuide.open)sizeGuide()}).observe($('monitor'));
  focusGuide.addEventListener('touchmove',e=>e.stopPropagation(),{passive:true});
  focusGuide.addEventListener('wheel',e=>e.stopPropagation(),{passive:true});
  $('focusDistance').oninput=e=>changeFocus(0,Number(e.target.value));
  $('focusIris').oninput=e=>changeAperture(null,Number(e.target.value));
  function changeAperture(e,requested){
    if(reelBusy||playing&&!live&&!rec)return;
    const cam=studioOn?cineCam:camera;
    const delta=e?(e.deltaY||e.deltaX)*(e.deltaMode===1?16:e.deltaMode===2?160:1):0;
    if(!delta&&!requested)return;
    const aperture=requested??T.MathUtils.clamp((cam.userData.aperture||2.8)*Math.exp(T.MathUtils.clamp(delta,-160,160)*.0035),1,22);
    const focus=cam.userData.focus||focusAt(cam);
    if(studioOn){
      const f=recordControl();
      if(!f)return;
      f.aperture=aperture;f.focus=focus;
    }else{
      if(!cam.userData.focus)changeFocus();
      notifyShot('光圈 f/'+aperture.toFixed(1));
    }
    cam.userData.aperture=aperture;cam.userData.focus=focus;readFocus(cam);dirty=true;
  }
  function changeFocus(delta=null,requested){
    if(reelBusy||playing&&!live&&!rec)return;
    const cam=studioOn?cineCam:camera;
    const value=cam.userData.focus||0;
    const distance=requested??(delta===null?(value?0:focusAt(cam)):
      T.MathUtils.clamp((value||focusAt(cam))*Math.exp(delta*.0025),.12,25));
    if(studioOn){
      if(cameraBlocked()||countdown)return;
      if(!rec&&!live&&(focusKeys.length||frames.length||seek!==null))writeFocus(distance);
      else{
        const f=recordControl();if(!f)return;
        f.focus=distance;
      }
    }else{
      camera.zoom=distance?1.65:1;camera.updateProjectionMatrix();
      document.body.toggleAttribute('data-concentrate',!!distance);
      $('leaveFocus').hidden=!distance;
      if(!distance)focusGuide.open=false;
    }
    cam.userData.focus=distance;readFocus(cam);
    dirty=true;
  }
  host.append(focusGuide);
  $('focusCam').onclick=()=>changeFocus();
  $('leaveFocus').onclick=()=>{if(camera.userData.focus)changeFocus()};
  function renderMonitor(still=false){
    if(!studioOn)return;
    if(playing||countdown||movement||live)releaseFrame();
    sceneLighting(countdown?.start??positionTime(),trackFlags.lights?.off?[]:lightClips);
    const performer=movement||(!playing&&staged);
    if(recalledFrame){
      actorVisibility(trackFlags);
      for(const {kind,...data} of Object.values(recalledFrame.bikes||{})){
        if(roadBikes.has(kind))showCycle(roadBikes.get(kind),{kind,...data});
      }
      if(recalledFrame.office)showChair(recalledFrame.office);
      for(const {id,value:v} of recalledFrame.actors){
        const p=catalog[id];if(!p?.actor||trackFlags[id]?.off)continue;
        placeActor({...p,...v,panel:v.button?new T.Vector3().fromArray(v.button):null},v.stride||0,v.gait||0);
        posedActors.add(p);if(v.carry&&p.rig)studioBottle(p.rig,v);
      }
    }else positionActors(events,countdown?.start??positionTime(),performer||staticRole(events,parkedStage),trackFlags,staticRoles);
    cast[3].rig?.wind(staged?performance.now()/1000:positionTime());
    if(rec)for(const [p,pose] of filmPoses){
      if(trackFlags[p.id]?.off)continue;
      const v=eventPose(events,p,positionTime());
      placeActor({...p,...v,pose},v.stride%1,v.gait);posedActors.add(p);
    }
    if(countdown)previewPose(countdown.start/timeline());
    else if(!live)previewPose(playing?playFraction(rec&&seconds*(1-step)<=1/30+1e-7?1:step):(seek??currentCamera().at/timeline()));
    readFocus(cineCam);
    const focal=cineCam.userData.focus;
    $('focusCam').textContent=focal?'F · '+focal.toFixed(2)+' m':'F · 對焦';
    $('focusCam').setAttribute('aria-pressed',String(!!focal));
    updatePhone();updateCameraUI();pinLayer.visible=false;
    $('lensRead').textContent=(10.125/Math.tan(T.MathUtils.degToRad(cineCam.fov/2))).toFixed(1)+' mm  ·  f/'+(cineCam.userData.aperture||2.8).toFixed(1);
    const ratio=renderer.getPixelRatio(),w=gl.width,h=gl.height;
    const a=Math.min(w,h*cineCam.aspect),b=a/cineCam.aspect;
    renderer.setViewport(0,0,a/ratio,b/ratio);
    if(performer){
      const {view,p,value}=performer;view.aspect=cineCam.aspect;view.updateProjectionMatrix();
      view.position.set(value.x,1.44+streetLevel(-value.y,value.x),-value.y);
      $('lensRead').textContent=(movement||countdown?'第三身 · ':'試位 · ')+p.name;
      renderCamera(followActor(p,view));
    }else renderCamera(cineCam);
    if(!still){
      previewCtx.drawImage(gl,0,h-b,a,b,0,0,film.width,film.height);
      rec?.pushFrame();
    }
    renderer.setViewport(0,0,w/ratio,h/ratio);
    if(!live){
      pinLayer.visible=true;
      const s=T.MathUtils.clamp(24*(overhead.right-overhead.left)/host.clientWidth,.1,.62);
      marks.forEach((m,i)=>{m.visible=i!==1;m.position.copy(pins[i]);m.position.y=3.9;m.scale.setScalar(s*(i===selectedPin?1.26:1))});
      const eye=cineCam.position.clone();eye.y=3.8;
      const aim=filmTarget.clone();aim.y=3.8;
      const dir=aim.clone().sub(eye).normalize().multiplyScalar(.58);
      const edge=dir.clone().applyAxisAngle(new T.Vector3(0,1,0),Math.PI/2).multiplyScalar(18/parseFloat($('lens').value));
      const mid=eye.clone().add(dir);
      const list=[aim,eye,mid.clone().add(edge),mid.clone().sub(edge),eye];
      if(rig.value!=='gimbal')list.push(...frames.map(({eye:v})=>new T.Vector3(v.x,3.8,v.z)));
      if(guide.geometry.attributes.position?.count!==list.length){guide.geometry.dispose();guide.geometry=new T.BufferGeometry()}
      guide.geometry.setFromPoints(list);guide.frustumCulled=false;
    }
  }

  const third=camera.clone();
  const buttons=[...document.querySelectorAll('[data-pose]')];
  function playerUI(){
    walkHelp(mouseFollow,!!player);
    $('pocket').hidden=!!player;
    if(player)showPhone(false);
    $('who').textContent=player?player.name:'POV';
    $('who').dataset.slot=player?cast.indexOf(player)+1:5;
    $('posePad').hidden=!player||!!player.carry;
    for(const b of buttons)if(b.dataset.pose==='4'){
      b.disabled=!!player?.seat;b.title=b.disabled?'坐低時唔可以微踎':'微踎';
    }
    for(const b of buttons)b.setAttribute('aria-pressed',String(Number(b.dataset.pose)>0&&(player?.pose>=8?1:Math.min(player?.pose,5))===Number(b.dataset.pose)));
    $('togglePose').querySelector('small').textContent=player?.pose?'收起':'恢復';
    $('who').style.setProperty('--shirt',['#fc8a49','#74c885','#adb2bd','#d6af82','#efce8e'][cast.indexOf(player)<0?4:cast.indexOf(player)]);
    dirty=true;
  }
  // A decoded image can still fail to upload (including a silent black
  // texture on a memory-limited GPU). Check the actual sampled atlas before
  // replacing a working material. FM1's four atlases all contain bright UVs.
  const probeTarget=new T.WebGLRenderTarget(8,8,{depthBuffer:false});
  const probeMaterial=new T.MeshBasicMaterial({toneMapped:false});
  const probeQuad=new T.Mesh(new T.PlaneGeometry(2,2),probeMaterial);
  probeQuad.frustumCulled=false;
  const probePixels=new Uint8Array(8*8*4);
  function atlasReady(map){
    if(ctx.isContextLost())return false;
    const prior=renderer.getRenderTarget();
    try{
      probePixels.fill(0);
      probeMaterial.map=map;
      renderer.setRenderTarget(probeTarget);
      renderer.render(probeQuad,flatCam);
      renderer.readRenderTargetPixels(probeTarget,0,0,8,8,probePixels);
      const ok=ctx.getError()===ctx.NO_ERROR;
      return ok&&probePixels.some((c,i)=>i%4!==3&&c>4);
    }finally{
      probeMaterial.map=null;
      renderer.setRenderTarget(prior);
    }
  }
  function actorSurfaces(rig){
    const surfaces=new Set();
    rig.visual.traverse(o=>{
      if(o.isSkinnedMesh&&o.material.map&&!o.material.name.includes('restored face'))surfaces.add(o.material);
    });
    return surfaces;
  }
  function swapAtlas(rig,image){
    const old=rig.atlas;
    // Texture.clone shares its Source. Make a separate source so that
    // preparing the candidate cannot mutate the old material's pixels.
    const next=old.clone();
    next.source=new T.Source(image);next.needsUpdate=true;
    try{
      if(!atlasReady(next))return false;
      for(const mat of rig.surfaces)mat.map=next;
      rig.atlas=next;
      old.dispose();
      if(old.image!==rig.originalImage)old.image.close?.();
      dirty=true;
      return true;
    }finally{
      if(rig.atlas!==next){next.dispose();image.close?.()}
    }
  }
  function ensureBaseAtlas(rig){
    if(atlasReady(rig.atlas))return;
    // Retry through a smaller canvas upload if the native image path failed.
    const canvas=document.createElement('canvas');
    canvas.width=canvas.height=1024;
    canvas.getContext('2d').drawImage(rig.originalImage,0,0,1024,1024);
    if(!swapAtlas(rig,canvas))throw Error('角色貼圖未能載入顯示卡');
  }
  let atlasQueue=Promise.resolve(),allowHD=true;
  async function originalAtlas(p){
    if(!allowHD||ctx.isContextLost()||p.rig.atlas.image!==p.rig.originalImage)return;
    const response=await fetchAsset('./'+p.id+'-4k.jpg?v=52',{priority:'low'});
    if(!response.ok)return;
    const atlas=await createImageBitmap(await response.blob());
    if(!allowHD||atlas.width!==4096||atlas.height!==4096){atlas.close();return}
    if(!swapAtlas(p.rig,atlas))allowHD=false;
  }

  async function fetchActor(p){
    if(p.rig||p.pending)return;
    p.pending=true;
    try{
      const embed=$(p.id+'Data');
      let bytes;
      if(embed)bytes=Uint8Array.from(atob(embed.textContent),c=>c.charCodeAt(0));
      else{
        const res=await fetchAsset('./'+p.id+'.bin?v=53');
        if(!res.ok)throw Error(res.status);
        bytes=new Uint8Array(await res.arrayBuffer());
      }
      const rig=rigActor(await model(bytes,true),cast.indexOf(p));
      rig.surfaces=actorSurfaces(rig);
      rig.atlas=rig.surfaces.values().next().value.map;
      rig.originalImage=rig.atlas.image;
      ensureBaseAtlas(rig);
      p.rig=rig;
      p.rig.visual.visible=!studioOn||!trackFlags[p.id]?.off;
      scene.add(p.rig.visual);placeActor(p);dirty=true;
      if(!embed&&!mobile&&!new URLSearchParams(location.search).has('lite')&&renderer.capabilities.maxTextureSize>=4096&&
         (navigator.deviceMemory??8)>=6&&!navigator.connection?.saveData&&typeof createImageBitmap==='function'){
        atlasQueue=atlasQueue.then(()=>originalAtlas(p)).catch(e=>console.warn('保留角色原圖',p.id,e));
      }
      if(player===p)notifyShot(p.name+' · 1–5 擺姿勢');
    }catch(e){console.warn(p.name,e);notifyShot(p.name+' 載入失敗，切換角色重試')}
    finally{p.pending=false}
  }
  const visitor={name:'POV'},subject=()=>player||visitor;
  const waterParts=catalog.stool.parts.filter(({obj})=>/^(Water bottle|Bottle |Blue water bottle)/i.test(obj.name));
  const waterRoot=new T.Group(),waterCenter=pos(catalog.stool.x0+.042,catalog.stool.y0,.688);
  let cap=null;
  for(const {obj,start} of waterParts){
    const part=obj.clone();part.position.copy(start).sub(waterCenter);
    waterRoot.add(part);if(/cap/i.test(obj.name))cap=part;
  }
  scene.add(waterRoot);waterRoot.visible=false;
  let holder=null,placed=null,drinkTime=0,exchange=null,seatMotion=null,pressTime=0,pressOwner=null;
  const bottleRest=()=>movePoint(catalog.stool,waterCenter);
  const waterPoint=()=>placed||bottleRest();
  const near=(c,r)=>Math.hypot(camera.position.x-c.x,camera.position.z-c.z)<r;
  const seatedAt=id=>[visitor,...cast].some(p=>p.seat===id);
  const available=id=>!seatedAt(id);
  const actorSeat=id=>id==='ledge'?0:id==='chair'?chairYaw(visibleChair):catalog[id].r;
  function chairExit(c,rider){
    const yaw=chairYaw(c);
    for(const radius of [.56,.72,.91])for(const turn of [0,35,-35,70,-70,100,-100,145,-145,180]){
      const a=rad(yaw+turn),x=c.x+radius*Math.sin(a),z=-c.y+radius*Math.cos(a);
      if(!canWalk(x,z)||Math.hypot(x-c.x,z+c.y)<.45||cast.some(p=>p!==rider&&Math.hypot(x-p.x,z+p.y)<.36))continue;
      return new T.Vector3(x,1.44+streetLevel(z,x),z);
    }
    return safeSpot(pos(c.x,c.y,1.44));
  }
  function chairClear(x,y,c,rider){
    const radius=office.w/2+.01;
    if(x<catalog.west.x+radius||x>catalog.east.x-radius||y<.19||y>catalog.north.y-radius)return false;
    if(festive&&seasonTree&&!tree.enabled&&Math.hypot(x+1.61,y+.83)<.64)return false;
    for(const o of items){
      if(o===office||o===rider||o.small)continue;
      const dist=(a,b)=>o.actor?Math.hypot(a-o.x,b-o.y)-.205:distanceTo(o,a,b);
      const gap=dist(x,y);
      if(gap<radius&&gap<dist(c.x,c.y)-1e-8)return false;
    }
    return true;
  }
  function steerChair(v,dt){
    const take=studioOn?actorTake():null;
    const c=take?chairState(v.office||visibleChair):office;
    const turn=T.MathUtils.clamp(+keys.has('a')-keys.has('d')-steering.x,-1,1)*104*dt;
    const throttle=T.MathUtils.clamp(+keys.has('w')-keys.has('s')-steering.y,-1,1);
    const target=throttle*(slowWalk?.38:.93);
    const previousDrive=v.drive;
    v.drive=T.MathUtils.damp(v.drive||0,target,throttle?7:13,dt);
    if(!throttle&&Math.abs(v.drive)<.009)v.drive=0;
    if(!turn&&!v.drive&&!previousDrive)return;
    const steps=Math.max(1,Math.ceil(dt/.016)),ds=v.drive*dt/steps;
    for(let i=0;i<steps;i++){
      c.r=wrapAngle(c.r+turn/steps);
      const a=rad(chairYaw(c)),x=c.x+ds*Math.sin(a),y=c.y-ds*Math.cos(a);
      if(ds&&chairClear(x,y,c,take?.p||v)){c.x=x;c.y=y;c.roll=(c.roll||0)+ds}
      else if(ds)v.drive=0;
    }
    showChair(c);
    const at=seatPos('chair');
    v.r=chairYaw(c);v.x=at.x;v.y=-at.z;v.seatX=at.x;
    if(take){
      v.office=c;v.goal=[at.x,at.z];
      take.view.rotation.y+=rad(turn);
    }else{
      camera.position.set(at.x,1.09,at.z);
      camera.rotation.y+=rad(turn);
      if(player)placeActor(v);
      v.returnPoint=chairExit(c,v);
    }
    dirty=true;
  }
  const ledge=()=>treads[0]?.edge??.37;
  function seatPos(id,at=camera.position){
    if(id==='ledge'){
      const x=T.MathUtils.clamp(at.x,-1.75,1.57),z=ledge()-.095;
      for(let i=0;i<=17;i++)for(const sign of [-1,1]){
        const sx=x+sign*i*.10;
        if(sx>=-1.75&&sx<=1.57&&![visitor,...cast].some(p=>p.seat==='ledge'&&Math.abs((p.seatX??p.x)-sx)<.48))
          return new T.Vector3(sx,0,z);
      }
      return new T.Vector3(99,0,z);
    }
    const o=id==='chair'?visibleChair:catalog[id],a=rad(actorSeat(id)),offset=id==='chair'?.047:0;
    return pos(o.x+Math.sin(a)*offset,o.y-Math.cos(a)*offset,0);
  }
  function canSit(id,at=camera.position){
    const s=seatPos(id,at);
    return (id==='ledge'||available(id))&&Math.hypot(at.x-s.x,at.z-s.z)<(id==='ledge'?1.05:1.48);
  }
  function candidates(at,view,p){
    if(p.seat){
      if(p.carry)return ['stand','drink','drop'];
      const w=waterPoint();
      return !holder&&Math.hypot(at.x-w.x,at.z-w.z)<1.2?['stand','take']:['stand'];
    }
    const dir=view.getWorldDirection(new T.Vector3()),options=[];
    function add(id,target,limit,bonus=0){
      const v=target.clone().sub(at),d=Math.hypot(v.x,v.z);
      if(d>limit||Math.abs(v.y)>2.45)return;
      const aim=v.normalize().dot(dir);
      options.push([id,d-.54*aim+bonus]);
    }
    if(p.carry)return ['drop','drink'];
    if(p.ride)return p.ride.mode==='ride'?['park-'+p.ride.kind]:[];
    if(p.bikeKind)return ['park-'+p.bikeKind];
    for(const [kind,b] of roadBikes){
      if(b.display.mode||cast.some(other=>other!==p&&other.ride?.kind===kind))continue;
      const target=b.bike.position.clone().add(new T.Vector3(0,.89,0));
      const [along]=bikeCoords(b.display,at.x,at.z);
      if(Math.abs(along)<.89)add('lift-'+kind,target,1.19,-.24);
    }
    for(const id of ['chair','stool','ledge'])if(canSit(id,at)){
      const s=seatPos(id,at);s.y=id==='ledge'?0:.53;
      add(id,s,1.5,id==='ledge'?.19:0);
    }
    if(!holder)add('take',waterPoint(),1.35,dir.y<-.25?-.18:.19);
    const panel=at.x>5.08+liftSetback?innerPanel:outerPanel;
    add('lift',panel,1.6,-1);
    if(treeGroup.visible){
      const v=treeGroup.position.clone();v.y=1.2;
      if(v.clone().sub(at).normalize().dot(dir)>.44)add('tree',v,3.15,.25);
    }
    return options.sort((a,b)=>a[1]-b[1]).map(a=>a[0]);
  }
  function sitDown(id){
    const p=subject(),stand=id==='stand';
    if(seatMotion||exchange||drinkTime||(!stand&&!canSit(id)))return;
    if(stand){if(!p.seat)return;id=p.seat}
    const spot=seatPos(id),yaw=actorSeat(id);
    if(!stand){
      if(id==='stool'&&!holder&&!placed)placed=movePoint(catalog.stool,pos(catalog.stool.x0-.13,catalog.stool.y0-.276,.104));
      p.returnPoint=camera.position.clone();p.returnQ=camera.quaternion.clone();
      p.seat=id;p.seatX=spot.x;p.sit=0;
      if(player){if(p.pose===4)p.pose=0;p.r=(yaw+360)%360;playerUI()}
    }
    if(id==='chair'){
      p.drive=0;
      if(stand)p.returnPoint=chairExit(office,p);
      else notifyShot(mobile?'搖桿前後碌 · 左右轉向':'W / S 前後碌 · A / D 轉椅 · E 起身');
    }
    const dest=stand?safeSpot(p.returnPoint):new T.Vector3(spot.x,id==='ledge'?.81:id==='chair'?1.09:1.25,spot.z);
    const q=stand?(id==='chair'?camera.quaternion.clone():p.returnQ):new T.Quaternion().setFromEuler(new T.Euler(player?-.22:-.11,rad(yaw)+(player?0:Math.PI),0,'YXZ'));
    seatMotion={p,stand,origin:camera.position.clone(),dest,q,from:camera.quaternion.clone(),t:0};
    gait=0;keys.clear();releaseStick();dirty=true;
  }
  function occupy(dt){
    const a=seatMotion;if(!a)return;
    a.t=Math.min(1,a.t+dt/.62);
    const u=T.MathUtils.smoothstep(a.t,0,1);
    const p=a.p;p.sit=a.stand?1-u:u;
    camera.position.lerpVectors(a.origin,a.dest,u);camera.quaternion.slerpQuaternions(a.from,a.q,u);
    if(player){p.x=camera.position.x;p.y=-camera.position.z;placeActor(p)}
    if(a.t===1){
      if(a.stand){p.seat=null;p.sit=0}
      seatMotion=null;playerUI();caption.textContent=p.seat?(p.seat==='ledge'?'門口台階':p.seat==='chair'?'辦公椅':'木凳'):'門口';
    }
    dirty=true;
  }
  function moveWater(){
    const p=subject();
    if(drinkTime||exchange||seatMotion||holder&&holder!==p)return;
    const take=!holder;
    if(take&&!near(waterPoint(),1.35))return;
    let point=waterPoint().clone();
    if(!take){
      if(!seatedAt('stool')&&near(bottleRest(),1.18))point=bottleRest();
      else{
        const dir=camera.getWorldDirection(new T.Vector3());dir.y=0;dir.normalize();
        point=camera.position.clone().addScaledVector(dir,.4);
        for(const a of [0,1.57,-1.57,3.14]){
          const v=dir.clone().applyAxisAngle(new T.Vector3(0,1,0),a).multiplyScalar(.39).add(camera.position);
          if(canWalk(v.x,v.z)){point=v;break}
        }
        point.y=support(point.x,point.z)+.104;
      }
    }
    if(player){
      if(p.pose)p.lastPose=p.pose;p.pose=0;
      if(!p.seat){p.r=(360+Math.round(T.MathUtils.radToDeg(Math.atan2(point.x-p.x,point.z+p.y)))+22)%360}
      playerUI();
    }
    p.reachPoint=point.clone();p.reachPoint.y+=.035;
    exchange={p,point,t:0,take};gait=0;keys.clear();releaseStick();dirty=true;
  }
  function drink(){
    if(holder!==subject()||exchange||seatMotion||drinkTime)return;
    drinkTime=.001;dirty=true;
  }
  function updateWater(dt){
    if(drinkTime&&holder){
      drinkTime+=dt;
      holder.sip=T.MathUtils.smoothstep(drinkTime,0,.52)*(1-T.MathUtils.smoothstep(drinkTime,1.33,1.95));
      if(drinkTime>=1.95){drinkTime=0;holder.sip=0}
      dirty=true;
    }
    if(exchange){
      const a=exchange,p=a.p;
      a.t=Math.min(1,a.t+dt/.78);p.grab=Math.sin(a.t*Math.PI);
      if(a.t>=.5){holder=a.take?p:null;p.carry=a.take;placed=a.take||a.point.distanceTo(bottleRest())<.001?null:a.point}
      if(p.rig)placeActor(p);
      if(a.t===1){p.grab=0;p.reachPoint=null;exchange=null;if(p.rig)placeActor(p);playerUI()}
      dirty=true;
    }
    if(!dirty&&!drinkTime&&!exchange)return;
    const custom=!!(holder||placed||exchange);
    for(const {obj} of waterParts)obj.visible=!custom;
    waterRoot.visible=custom;
    if(!custom)return;
    waterRoot.quaternion.identity();waterRoot.scale.setScalar(1);
    if(cap)cap.visible=!drinkTime||holder?.sip<.1;
    const p=exchange?.p||holder;
    if(!p){waterRoot.position.copy(placed);return}
    const sip=p.sip||0;
    if(p===visitor){
      waterRoot.visible=!studioOn&&!overview&&!player;
      camera.updateMatrixWorld();
      waterRoot.position.set(.18-.17*sip,-.155+.056*sip,-.44+.24*sip).applyMatrix4(camera.matrixWorld);
      waterRoot.quaternion.copy(camera.quaternion).multiply(new T.Quaternion().setFromEuler(new T.Euler(sip*1.76,0,.15)));
    }else if(p.rig){
      if(p===holder)placeActor(p,p===player?stride:0,p===player?gait:0);
      const {wrist,visual}=p.rig;
      visual.updateMatrixWorld(true);
      wrist.getWorldPosition(waterRoot.position);
      waterRoot.position.add(new T.Vector3(.054+.015*sip,-.057+.071*sip,.035-.012*sip).applyQuaternion(visual.quaternion));
      waterRoot.quaternion.copy(visual.quaternion).multiply(new T.Quaternion().setFromEuler(new T.Euler(-1.84*sip,0,-.16+.32*sip)));
    }else waterRoot.position.copy(waterPoint());
    if(exchange){
      const u=T.MathUtils.smoothstep(exchange.t,.14,.86);
      waterRoot.position.lerp(exchange.point,exchange.take?1-u:u);
      waterRoot.position.y+=.064*Math.sin(exchange.t*Math.PI);
    }
  }
  const interactions=$('interactions');
  function actionsHere(){
    if(!player||overview||studioOn||seatMotion||exchange||drinkTime||pressTime)return [];
    const p=subject();
    return candidates(camera.position,camera,p).filter(k=>k!=='tree'||nearTree());
  }
  function interact(id=actionsHere()[0]){
    if(!player)return;
    if(!id&&(player.bikeKind||player.ride))return;
    if(!id&&!studioOn&&!overview)notifyShot('行近單車、門口、座椅、水樽、燈飾或𨋢掣再撳 E');
    if(!id||studioOn||overview||seatMotion||exchange||pressTime||drinkTime)return;
    if(camera.userData.focus)changeFocus();
    if(/^(lift|park)-/.test(id)){
      if(!actionsHere().includes(id))return;
      handleBike(player,id);
    }else if(id==='lift')callLift();
    else if(id==='tree')switchTree();
    else if(id==='drink')drink();
    else if(id==='drop'||id==='take')moveWater();
    else sitDown(id);
  }
  const prompts={'lift-giant':'拉出 GIANT 上車','lift-wine':'拉出酒紅單車上車','lift-cargo':'上三輪車','park-giant':'落車泊好','park-wine':'落車泊好','park-cargo':'停泊三輪車',ledge:'坐門口台階',tree:'燈飾',lift:'撳𨋢',chair:'坐辦公椅',stool:'坐木凳',stand:'企起身',take:'拎水',drink:'飲水',drop:'放低水樽'};
  function actionLabel(i,id){
    if(i===0)return 'E · ';
    if(i===1)return id==='drink'?'⌘E / F · ':'⌘E · ';
    return id==='drink'?'F · ':'';
  }
  function updateActions(){
    const list=actionsHere(),token=list.join();
    if(interactions.dataset.list===token)return;
    interactions.dataset.list=token;interactions.replaceChildren();
    list.forEach((id,i)=>{
      if(!prompts[id]||id==='tree'||id==='lift')return;
      const b=document.createElement('button');b.dataset.action=id;
      b.textContent=actionLabel(i,id)+prompts[id];
      b.onclick=()=>interact(id);interactions.append(b);
    });
  }
  const camActions=$('camActions');
  const actorTake=()=>movement||(playing?null:staged);
  function studioActions(){
    const a=actorTake();
    if(!a||!studioOn||quickPlan||reelBusy||!drawer.hidden||captureBox.open)return [];
    return candidates(pos(a.value.x,a.value.y,1.44),a.view,a.value);
  }
  function studioAction(id){
    const a=actorTake();
    if(!a||!studioOn||quickPlan||!id)return;
    a.hold=false;
    const v=a.value,at=pos(v.x,v.y,1.44);
    if(/^(lift|park)-/.test(id)){
      if(!studioActions().includes(id))return;
      releaseFrame();handleBike(v,id);
    }else if(id==='tree'){
      if(festive&&seasonTree)festiveLit=!festiveLit;else tree.lit=!tree.lit;
      treeLights(0);
    }else if(id==='lift'){
      pressedInside=at.x>5.08+liftSetback;pressOwner=null;approach=null;pressTime=.001;
      const b=pressedInside?innerPanel:outerPanel;
      v.r=T.MathUtils.radToDeg(Math.atan2(b.x-v.x,b.z+v.y));v.button=b.toArray();v.push=.001;
    }else if(id==='take'||id==='drop'){
      v.carry=id==='take';v.sip=0;v.drinking=0;
      if(!v.carry){
        const aim=a.view.getWorldDirection(new T.Vector3());
        const dest=at.clone().addScaledVector(aim,.38);
        v.bottle=at.distanceTo(bottleRest())<1.65?null:[dest.x,support(dest.x,dest.z)+.104,dest.z];
        placed=v.bottle?new T.Vector3().fromArray(v.bottle):null;
      }else v.bottle=null;
    }else if(id==='drink'){v.drinking=.001}
    else if(id==='stand'||canSit(id,at)){
      if(id!=='stand'){
        const spot=seatPos(id,at);
        if(id==='chair'){v.office=chairState(visibleChair);v.drive=0}
        v.origin=[at.x,at.z,v.r||0];v.seat=id;v.sit=0;v.r=actorSeat(id);v.rise=false;
        a.view.rotation.set(-.18,rad(v.r),0,'YXZ');
        v.goal=[spot.x,spot.z];if(v.pose===4){v.pose=0;$('actPose').value='0'}v.gait=0;delete v.joints;
        if(id==='stool'&&!holder&&!placed&&!v.carry){
          placed=movePoint(catalog.stool,pos(catalog.stool.x0-.13,catalog.stool.y0-.276,.104));v.bottle=placed.toArray();
        }
      }else{
        if(v.seat==='chair'){
          const exit=chairExit(v.office||visibleChair,a.p);
          v.origin=[exit.x,exit.z,v.r];v.drive=0;
        }
        v.rise=true;
      }
      keys.clear();releaseStick();
    }
    dirty=true;
  }
  function rotateSeated(v,dt){
    if(!v?.seat||v.sit<1||v.rise)return;
    if(v.seat==='chair')return steerChair(v,dt);
    const delta=(Number(keys.has('a'))-Number(keys.has('d'))-steering.x)*95*dt;
    if(!delta)return;
    if(v===visitor)camera.rotation.y+=rad(delta);
    else {v.r+=delta;if(v===player)placeActor(player)}
    dirty=true;
  }
  function camActStep(v,dt){
    if(v.ride||v.bikeKind){advanceBike(v,dt);return}
    rotateSeated(v,dt);
    if(v.seat&&(v.rise||v.sit<1)){
      v.sit=T.MathUtils.clamp(v.sit+(v.rise?-1:1)*dt/.62,0,1);
      const u=T.MathUtils.smoothstep(v.sit,0,1);
      if(v.origin&&v.goal){
        v.x=T.MathUtils.lerp(v.origin[0],v.goal[0],u);v.y=-T.MathUtils.lerp(v.origin[1],v.goal[1],u);
      }
      if(v.rise&&!v.sit){v.seat=null;v.rise=false;v.r=v.origin?.[2]||0}
      dirty=true;
    }
    if(v.drinking){
      v.drinking+=dt;v.sip=T.MathUtils.smoothstep(v.drinking,0,.52)*(1-T.MathUtils.smoothstep(v.drinking,1.33,1.95));
      if(v.drinking>=1.95)v.drinking=0;
      dirty=true;
    }
    if(v.push){v.push+=dt;v.press=T.MathUtils.smoothstep(v.push,0,.3)*(1-T.MathUtils.smoothstep(v.push,.39,.66));if(v.push>.66)v.push=0;dirty=true}
  }
  function studioBottle(rig,v){
    for(const {obj} of waterParts)obj.visible=false;
    waterRoot.visible=true;waterRoot.scale.setScalar(1);
    rig.visual.updateMatrixWorld(true);rig.wrist.getWorldPosition(waterRoot.position);
    waterRoot.position.add(new T.Vector3(.054,-.057+.071*(v.sip||0),.035).applyQuaternion(rig.visual.quaternion));
    waterRoot.quaternion.copy(rig.visual.quaternion).multiply(new T.Quaternion().setFromEuler(new T.Euler(-1.84*(v.sip||0),0,-.16)));
  }
  function actionHud(){
    const ids=studioActions(),token=ids.join();
    $('actPose').querySelector('option[value="4"]').disabled=!!actorTake()?.value?.seat;
    if(rec){
      const p=filmActor();
      $('filmPose').querySelector('option[value="4"]').disabled=!!(p?.seat||p&&eventPose(events,p,positionTime()).seat);
    }
    if(camActions.dataset.list===token)return;
    camActions.dataset.list=token;camActions.replaceChildren();
    ids.forEach((id,i)=>{
      const b=document.createElement('button');
      b.textContent=actionLabel(i,id)+prompts[id];
      b.onclick=()=>studioAction(id);camActions.append(b);
    });
  }
  function actKey(e){
    if(e.repeat)return;
    if(!actorTake()){
      if(!reelBusy&&(!playing||rec)){keys.add('e');flyKey(.025)}
      return;
    }
    const id=studioActions()[0];
    if(id)studioAction(id);
    else if(!actorTake().value.bikeKind&&!actorTake().value.ride)notifyShot('行近單車、門口、座椅、水樽、燈飾或𨋢掣再撳 E');
  }
  function releasePlayer(){
    if(player){letGo(player);if(player.ride)player.ride={...player.ride,speed:0};placeActor(player)}
    player=null;freeView=null;gait=0;playerUI();
  }
  function switchTo(p){
    if(studioOn||overview||seatMotion||exchange||drinkTime||pressTime)return;
    if(!player&&camera.userData.focus)changeFocus();
    if(!player)freeView={at:camera.position.clone(),q:camera.quaternion.clone(),fov:standardFov,label:caption.textContent};
    if(player){letGo(player);if(player.ride)player.ride={...player.ride,speed:0};placeActor(player)}
    player=p;walking.speed=0;gait=0;stride=0;keys.clear();releaseStick();details.value='';
    if(player){
      const v=p.ride?pos(p.x,p.y,1.44+streetLevel(-p.y,p.x)):p.seat?pos(p.x,p.y,p.seat==='ledge'?.81:p.seat==='chair'?1.09:1.25):safeSpot(pos(p.x,p.y,1.44+streetLevel(-p.y,p.x)));
      p.x=v.x;p.y=-v.z;camera.position.copy(v);
      camera.rotation.set(-.12,p.ride?p.ride.a-Math.PI/2:p.seat?rad(p.r):0,0,'YXZ');
      standardFov=59;caption.textContent=p.name;
      placeActor(p);
      if(!p.rig){notifyShot('載入 '+p.name+'…');void fetchActor(p)}
    }else if(freeView){
      camera.position.copy(freeView.at);camera.quaternion.copy(freeView.q);
      standardFov=freeView.fov;caption.textContent=freeView.label;freeView=null;
    }
    updateLens();playerUI();
  }
  function cycle(delta){
    const i=player?cast.indexOf(player):4;
    switchTo(cast[(i+delta+5)%5]||null);
  }
  function gesture(current,reverse,thumb){
    const choices=thumb?[1,8,9]:[5,6,7],index=choices.indexOf(current);
    const i=index<0?(reverse?2:0):(index+(reverse?2:1))%3;
    notifyShot(['雙手','左手','右手'][i]+(thumb?'讚':' V'));
    return choices[i];
  }
  function strike(n,reverse=false){
    if(studioOn||overview||exchange||seatMotion||drinkTime||pressTime||subject().carry||subject().seat&&(!player||n===4))return;
    if(!player){if(!n)return;switchTo(cast[0])}
    const p=player;
    if(p.pose)p.lastPose=p.pose;
    if(n===5||n===1)n=gesture(p.pose,reverse,n===1);
    p.pose=n||(p.pose?0:(p.seat&&p.lastPose===4?1:p.lastPose||1));
    if(p.pose)p.lastPose=p.pose;

    placeActor(p,stride,gait);playerUI();
  }
  $('prevPerson').onclick=()=>cycle(-1);$('nextPerson').onclick=()=>cycle(1);
  $('who').onclick=()=>player?switchTo(null):cycle(1);
  for(const b of buttons)b.onclick=e=>strike(Number(b.dataset.pose),e.shiftKey);
  playerUI();
  // Move the actor along a continuously turning heading, with shorter steps
  // on a tight turn. The same integrator drives rehearsal and recorded takes.
  const walking={speed:0};
  function locomotion(v,p,yaw,dt){
    const forward=+keys.has('w')-keys.has('s')-steering.y;
    const side=+keys.has('d')-keys.has('a')+steering.x;
    const input=Math.min(1,Math.hypot(forward,side));
    const target=T.MathUtils.radToDeg(yaw+Math.atan2(side,-forward));
    const count=Math.max(1,Math.ceil(dt/.016)),h=dt/count;
    for(let i=0;i<count;i++){
      const delta=input?angleDelta(v.r,target):0;
      const turn=T.MathUtils.clamp(delta*(1-Math.exp(-13*h)),-420*h,420*h);
      v.r=wrapAngle(v.r+turn);
      const stair=Math.abs(v.x)<2.08&&treads.some(t=>Math.abs(t.edge+v.y)<.3);
      const pace=slowWalk?.38:stair?.92:keys.has('shift')?2.35:1.1;
      const goal=pace*input*Math.max(0,Math.cos(rad(delta-turn)));
      const speed=v.speed||0,accel=goal<speed?10:5.6;
      v.speed=speed+T.MathUtils.clamp(goal-speed,-accel*h,accel*h);
      const step=h*v.speed,heading=rad(v.r);
      const x=v.x+Math.sin(heading)*step,y=v.y-Math.cos(heading)*step;
      const oldX=v.x,oldY=v.y;
      if(step&&pushStep(p,x,-v.y))v.x=x;
      if(step&&pushStep(p,v.x,-y))v.y=y;
      const distance=Math.hypot(v.x-oldX,v.y-oldY);
      if(step&&!distance)v.speed=0;
      const pivot=Math.abs(rad(turn))*.105;
      const activity=Math.min(1,Math.hypot(distance,pivot)/(h*.86||1));
      v.gait=T.MathUtils.damp(v.gait||0,activity,activity>v.gait?14:17,h);
      if(!activity&&v.gait<.006)v.gait=0;
      v.stride=(v.stride||0)+(distance+pivot*.58)/(.92*(p===cast[1]?.954:1)*Math.max(.47,v.gait));
    }
    dirty=true;
  }
  function advancePlayer(dt){
    if(!player||studioOn||overview||seatMotion||player.seat||pressTime||exchange){
      walking.speed=0;return;
    }
    if(player.bikeKind||player.ride){
      advanceBike(player,dt);walking.speed=0;
      camera.position.x=player.x;camera.position.z=-player.y;
      gait=player.gait||0;stride=player.stride||0;
      placeActor(player,stride,gait);return;
    }
    if(!walking.speed&&!gait&&!steering.lengthSq()&&!keys.size)return;
    const p=player;
    Object.assign(walking,{x:p.x,y:p.y,r:p.r,stride,gait});
    locomotion(walking,p,camera.rotation.y,dt);
    const {x,y,r}=walking;
    camera.position.y+=streetLevel(-y,x)-streetLevel(camera.position.z,camera.position.x);
    camera.position.x=p.x=x;camera.position.z=-(p.y=y);p.r=r;
    stride=walking.stride%1;gait=walking.gait;
    placeActor(p,stride,gait);
  }
  function walkCamera(){
    if(!player||overview||studioOn)return camera;
    return followActor(player,camera);
  }
  function followActor(actor,camera){
    third.copy(camera);
    const yaw=camera.rotation.y,dx=Math.sin(yaw),dz=Math.cos(yaw);
    const pitch=T.MathUtils.clamp(camera.rotation.x,-1.16,.95);
    const target=camera.position.clone();target.y-=actor.sit?.37:.44;
    let dist=(camera.aspect<1?1.68:2.08)*Math.cos(pitch);
    // Keep the boom on the near side of the corridor wall.
    if(dz>0&&target.z<2.83&&target.x>-7.7&&target.x<4.5+liftSetback)dist=Math.min(dist,(2.83-target.z)/dz);
    // Shorten the orbit at walls and bring the lens above the shoulder
    // when backing into a corner, without removing anyone from the scene.
    if(target.z<.28||target.x>1.18){
      for(let d=.12;d<=dist;d+=.06){
        const x=target.x+dx*d,z=target.z+dz*d;
        if(!returnHall(x,z,.08)&&z<.12&&(x<catalog.west.x+.12||x>catalog.east.x-.12||-z>catalog.north.y-.12||
          (x<catalog.angleWall.x+.08&&-z>catalog.boardWall.y-.1))){
          dist=Math.max(.1,d-.08);break;
        }
      }
    }
    if(target.x-Math.abs(dx*dist)<-7.02){
      for(let d=.04;d<=dist;d+=.035){
        const x=target.x+dx*d,z=target.z+dz*d;
        if((Math.abs(x-gate.x)<.113&&Math.abs(z-gate.z)>.75)||leaves.some(l=>leafClearance(l,x,z,.069)<0)){
          dist=Math.max(.045,d-.04);break;
        }
      }
    }
    // Keep the third-person lens clear of the other three people.
    // Stop the camera boom at the lift walls, and pass through the
    // doorway only while it is open and the lens fits through the gap.
    if(target.x+Math.max(0,dx*dist)>4.43){
      for(let d=.06;d<=dist;d+=.04){
        const x=target.x+dx*d,z=target.z+dz*d;
        if(returnHall(x,z,.08))continue;
        if((x>4.62+liftSetback&&x<5.19+liftSetback&&(Math.abs(z-1.745)>.38||doors.lift<.87))||
          (x>=5.19+liftSetback&&(x>6.79+liftSetback||Math.abs(z-1.745)>.82))||
          (x>3.77+liftSetback&&x<=4.62+liftSetback&&(z<.8||z>2.65))){
          dist=Math.max(.04,d-.05);break;
        }
      }
    }
    let boomLift=0;
    for(const p of cast){
      if(p===actor||!p.rig)continue;
      const other=p.rig.visual.position;
      const x=other.x-target.x,z=other.z-target.z;
      const along=x*dx+z*dz,cross=Math.abs(x*dz-z*dx);
      if(along<=.15||along>dist+.37||cross>.44)continue;
      const clearance=1-T.MathUtils.smoothstep(cross,.22,.44);
      const shorten=Math.min(dist,Math.max(1.45,along-.37));
      dist=T.MathUtils.lerp(dist,shorten,clearance);
      const rise=(1-T.MathUtils.smoothstep(along,dist,dist+.37))*clearance;
      boomLift=Math.max(boomLift,rise*Math.min(2.18,(p.sit?.68:1.08)*dist/Math.max(.3,along)));
    }
    third.position.set(target.x+dx*dist,target.y-Math.tan(pitch)*dist+boomLift,target.z+dz*dist);
    third.position.y=Math.max(streetLevel(third.position.z,third.position.x)+.10,third.position.y);
    if(dist<.95)third.position.y+=1.14*(1-T.MathUtils.smoothstep(dist,.2,.95));
    if(third.position.x>4.62+liftSetback)third.position.y=Math.min(1.87,third.position.y);
    third.lookAt(target);return third;
  }

  const phone=$('handset');
  function showPhone(on){
    if(on){
      if(camera.userData.focus)changeFocus();
      if(document.pointerLockElement===gl)document.exitPointerLock();
      openBlind(false);showOptions(false);keys.clear();releaseStick();
      const n=new Date();
      $('pTime').textContent=n.toTimeString().slice(0,5);
      $('pDay').textContent=n.toLocaleDateString('zh-HK',{month:'long',day:'numeric',weekday:'long'});
      phonePage(false);
    }
    phone.hidden=!on;$('pocket').setAttribute('aria-expanded',String(on));
  }
  function phonePage(on){
    $('lightingPage').hidden=!on;$('pApps').hidden=on;
    phone.classList.toggle('lighting',on);phone.scrollTop=0;
  }
  $('pocket').onclick=()=>showPhone(true);
  $('pClose').onclick=()=>studioOn?closeLights():showPhone(false);
  $('pBack').onclick=()=>studioOn?closeLights():phonePage(false);
  $('xmas').onclick=()=>season(!festive);
  for(const button of phone.querySelectorAll('[data-app]'))button.onclick=async()=>{
    const app=button.dataset.app;
    if(app==='lighting'){phonePage(true);return}
    if(app==='main'){setLighting({...lighting,main:!lighting.main});return}
    showPhone(false);
    if(app==='camera'||app==='library'){
      openHome(app==='library');
    }
    if(app==='edit')choose('edit');
    if(app==='snap')captureStill();
    if(app==='focus'&&!camera.userData.focus)changeFocus();
    if(app==='full')toggleInspect();
  };
  const lightDefault={main:true,mode:'off',color:'#ff9548',power:72,speed:45};
  let lighting={...lightDefault},lastFx=0;
  const shopLights=scene.children.filter(o=>o.isPointLight&&o.position.z<0&&o!==spark);
  const lampMaterials=[];
  geometry.traverse(o=>{
    if(!o.isMesh||o.parent.name.includes('Corridor fluorescent')||
      !/Cool white fluorescent|Warm tungsten|warm interior|vent edges|Yellow market reflector|Red enamel heat/.test(o.material.name))return;
    o.material=o.material.clone();lampMaterials.push([o.material,o.material.emissiveIntensity,o.material.color.clone()]);
  });
  const ceilingFill=scene.children.find(o=>o.isHemisphereLight);
  const strip=new T.Group(),rgbLamps=[],pixels=[];
  scene.add(strip);strip.visible=false;
  function buildStrip(){
    const barrel=new T.CylinderGeometry(.024,.024,.146,12),endCap=new T.MeshStandardMaterial({color:0x191919,roughness:.42});
    for(const z of [-.59,-3.65]){
      for(let i=0;i<16;i++){
        const lamp=new T.Mesh(barrel,new T.MeshBasicMaterial());
        lamp.rotation.z=Math.PI/2;
        lamp.position.set((i-7.5)*.146,2.59,z);
        strip.add(lamp);pixels.push(lamp.material);
      }
      for(const s of [-1,1]){
        const cap=new T.Mesh(new T.CylinderGeometry(.028,.028,.081,12),endCap);cap.rotation.z=Math.PI/2;
        cap.position.set(1.19*s,2.59,z);strip.add(cap);
        const cord=new T.Mesh(new T.CylinderGeometry(.004,.004,.73,5),endCap);
        cord.position.set(s*1.19,2.97,z);strip.add(cord);
        const l=new T.PointLight(0xffffff,0,4.9,2);l.position.set(.68*s,2.48,z);strip.add(l);rgbLamps.push(l);
      }
    }
  }
  function lightFx(t){
    if(!strip.visible)return;
    const {mode,color,power,speed}=displayedLight||lighting,f=t*(.06+.009*speed);
    pixels.forEach((m,i)=>{
      const u=(i%16)/16;
      if(mode==='rainbow')m.color.setHSL((f*.36+u*.73)%1,.94,.55);
      else m.color.set(color);
      const k=mode==='pulse'?.55+.45*Math.cos(f*Math.PI*2):mode==='chase'?.06+.94*Math.pow(.5+.5*Math.cos((u-f)*6.283),4):1;
      m.color.multiplyScalar(k*power*.047);
    });
    rgbLamps.forEach((l,i)=>{
      l.color.copy(pixels[4+i*8].color);l.intensity=3.6;
    });
  }
  function setLighting(state){
    lighting={...lightDefault,...state};
    applyLamps(lighting);syncLightForm(lighting);dirty=true;
  }
  function applyLamps(value){
    displayedLight=value;const on=value.main;
    for(const l of shopLights)l.visible=on;
    ceilingFill.intensity=on?.94:.16;
    scene.environmentIntensity=on?1:.16;
    for(const [mat,k,c] of lampMaterials){
      mat.emissiveIntensity=on?k:0;mat.color.copy(c).multiplyScalar(on?1:.36);
    }
    strip.visible=value.mode!=='off';
    if(strip.visible&&!pixels.length)buildStrip();
    lightFx(performance.now()*.001);
  }
  function syncLightForm(value){
    const on=value.main;
    $('mainLamp').setAttribute('aria-pressed',String(on));$('quickLamp').setAttribute('aria-pressed',String(on));
    $('lampState').textContent=on?'已開':'已關';
    $('lampSwitch').textContent=on?'舖頭主燈　開':'舖頭主燈　關';
    $('lampSwitch').setAttribute('aria-pressed',String(on));
    for(const key of ['color','speed','power','mode'])$('rgb'+key).value=value[key];
    $('powerRead').textContent=value.power+'%';
    $('speedRead').textContent=value.speed+'%';
    dirty=true;
  }
  let lightClips=[],chosenLight=null,displayedLight=null;
  const cloneLights=list=>(list||[]).map(c=>({...c,state:{...c.state}}));
  const cueAt=(clips,t)=>clips?.find(c=>t>=c.start-1e-7&&t<c.end-1e-7);
  const phoneSlot=document.createComment('POV phone');phone.before(phoneSlot);
  function sceneLighting(t,clips=lightClips,base=lighting){
    const cue=cueAt(clips,t),value=cue?.state||base;
    if(value!==displayedLight)applyLamps(value);
    lightFx(chosenLight&&cue===chosenLight&&!playing&&!reelBusy?performance.now()/1000:t-(cue?.start||0));
  }
  function closeLights(){
    if(phone.hasAttribute('data-cue')){
      phone.hidden=true;phone.removeAttribute('data-cue');phoneSlot.after(phone);
      phonePage(false);syncLightForm(lighting);
    }
    chosenLight=null;dirty=true;syncClipboard();
    for(const b of $('lightLane').querySelectorAll('.evClip'))b.setAttribute('aria-pressed','false');
  }
  function selectLight(c){
    if(blocked('lights')||!c||playing||countdown||reelBusy||quickPlan)return;
    if(selectedEvent||staged)arm(null);
    groupReset();keys.clear();stopChase();releaseStick();
    chosenLight=c;syncClipboard();
    if(positionTime()<c.start||positionTime()>=c.end)seekTo(c.start/timeline());
    document.body.append(phone);phone.dataset.cue='';phone.hidden=false;phonePage(true);
    syncLightForm(c.state);drawLights();dirty=true;
  }
  function addLight(){
    if(blocked('lights'))return notifyShot('請先解鎖或啟用燈光軌');
    if(!studioOn||playing||countdown||reelBusy||quickPlan)return;
    const total=timeline(),t=positionTime();
    let start=inTime>0||outTime!=null?inTime:t;
    if(start>total-1/30)start=0;
    const existing=cueAt(lightClips,start);
    if(existing){selectLight(existing);return}
    const end=Math.min(outTime??total,...lightClips.filter(c=>c.start>start).map(c=>c.start));
    if(end-start<1/30-.0001){notifyShot('請先揀一段空白時間');return}
    checkpoint();
    const state={...lighting};if(state.mode==='off')state.mode='solid';
    const c={id:rid(),start,end,state};
    lightClips.push(c);lightClips.sort((a,b)=>a.start-b.start);selectLight(c);
    saveProject();checkpoint();
  }
  function removeLight(){
    if(!chosenLight||playing||countdown||reelBusy)return;
    checkpoint();lightClips=lightClips.filter(c=>c!==chosenLight);closeLights();drawLights();saveProject();checkpoint();
  }
  function drawLights(){
    const row=$('lightLane'),total=timeline();
    row.replaceChildren();row.hidden=!lightClips.length;
    const title=document.createElement('button');title.className='trackTarget';title.textContent='燈光';title.onclick=addLight;row.append(title);
    trackControls(row,'lights','燈光');
    for(const c of lightClips){
      const b=document.createElement('button');b.className='evClip';b.inert=blocked('lights');
      const paint=()=>{
        b.style.left=100*c.start/total+'%';b.style.width=100*(c.end-c.start)/total+'%';
        const mode=$('rgbmode').querySelector('option[value="'+c.state.mode+'"]')?.textContent;
        b.style.setProperty('--tint',c.state.color);
        b.textContent=mode+' · '+c.state.power+'%';b.setAttribute('aria-pressed',String(chosenLight===c));
        b.title=c.start.toFixed(2)+' – '+c.end.toFixed(2)+' s · 拖動移位，拉兩端裁剪';
        if(c===chosenLight){$('fxIn').value=+c.start.toFixed(3);$('fxOut').value=+c.end.toFixed(3)}
      };
      row.append(b);paint();
      let drag=null,skip=false;
      b.onpointerdown=e=>{
        if(e.button||playing||countdown||reelBusy)return;
        skip=false;const r=b.getBoundingClientRect(),i=lightClips.indexOf(c),edge=Math.min(11,r.width/4);
        drag={x:e.clientX,a:c.start,z:c.end,min:lightClips[i-1]?.end??0,max:lightClips[i+1]?.start??total,
          side:e.clientX<r.left+edge?-1:e.clientX>r.right-edge?1:0};
        b.setPointerCapture(e.pointerId);
      };
      b.onpointermove=e=>{
        if(!drag||!b.hasPointerCapture(e.pointerId))return;
        const {x,a,z,side,min,max}=drag;
        if(!skip&&Math.abs(e.clientX-x)<3)return;
        skip=true;
        const delta=Math.round((e.clientX-x)*total*30/row.clientWidth)/30;
        if(side<0)c.start=T.MathUtils.clamp(a+delta,min,z-1/30);
        else if(side>0)c.end=T.MathUtils.clamp(z+delta,a+1/30,max);
        else{c.start=T.MathUtils.clamp(a+delta,min,max-(z-a));c.end=c.start+(z-a)}
        paint();dirty=true;
      };
      b.onpointerup=()=>{drag=null;if(skip){saveProject();checkpoint()}};
      b.onpointercancel=()=>{if(drag){c.start=drag.a;c.end=drag.z;drag=null;paint();dirty=true}};
      b.onclick=()=>{if(!skip)selectLight(c);skip=false};
    }
  }
  for(const field of ['fxIn','fxOut'])$(field).onchange=e=>{
    if(!chosenLight||playing)return;
    const c=chosenLight,i=lightClips.indexOf(c),t=e.target.valueAsNumber;
    if(Number.isFinite(t)){
      if(field==='fxIn')c.start=T.MathUtils.clamp(t,lightClips[i-1]?.end??0,c.end-1/30);
      else c.end=T.MathUtils.clamp(t,c.start+1/30,lightClips[i+1]?.start??timeline());
    }
    drawLights();seekTo(c.start/timeline());saveProject();
  };
  $('newFx').onclick=addLight;
  $('removeFx').onclick=removeLight;
  function changeLamp(update){
    const next={...(chosenLight?.state||lighting),...update};
    if(update.color&&update.mode===undefined&&['rainbow','off'].includes(next.mode))next.mode='solid';
    if(!chosenLight){setLighting(next);return}
    if(playing||countdown||reelBusy)return;
    chosenLight.state=next;syncLightForm(next);
    if(cueAt(lightClips,positionTime())!==chosenLight)seekTo(chosenLight.start/timeline());
    drawLights();dirty=true;
  }
  for(const key of ['color','speed','power','mode'])$('rgb'+key).oninput=e=>changeLamp({[key]:e.target.type==='range'?+e.target.value:e.target.value});
  $('lampSwitch').onclick=()=>changeLamp({main:!(chosenLight?.state||lighting).main});
  $('quickLamp').onclick=$('mainLamp').onclick;
  $('resetLight').onclick=()=>changeLamp(lightDefault);
  for(const b of phone.querySelectorAll('[data-swatch]'))b.onclick=()=>changeLamp({mode:'solid',color:b.dataset.swatch});
  let shotMove=shotMotion(),sessionOptics=null,shutterSpeed=60;
  function keepLens(){
    if(!studioOn||!currentCamera())return;
    sessionOptics={...cameraPreferences(sample(positionTime()/timeline()),filmAspect,shutterSpeed),motion:shotMove}
  }
  let walkReturn=null,aerialOn=false,flightAge=0,filmAspect='16:9';
  const syncFormat=mountAspectRatio({select:$('pRatio'),value:filmAspect,change:value=>{
    if(!studioOn||visibilityBusy())return;
    checkpoint();setFrameFormat(value);checkpoint();saveProject();
  }});
  // Keep every encoded frame within the 720p H.264 macroblock budget.
  function videoSize(name){
    const {ratio}=frameSize(name,1280);
    let cap=Math.min(1280,Math.floor(Math.sqrt(1280*720*Math.max(ratio,1/ratio))));
    for(;;cap-=2){
      const dim=frameSize(name,cap);
      if(Math.ceil(dim.width/16)*Math.ceil(dim.height/16)<=3600)return dim;
    }
  }
  function setFrameFormat(name){
    filmAspect=safeAspect(name);syncFormat(filmAspect);
    const {width,height}=videoSize(filmAspect);
    if(film.width!==width||film.height!==height){film.width=width;film.height=height}
    cineCam.aspect=width/height;cineCam.updateProjectionMatrix();
    $('monitor').style.setProperty('--film-ratio',String(cineCam.aspect));
    if(studioOn)resize();
    dirty=true;
  }
  function prepareOutput(shot){
    const {width,height}=videoSize(shot.aspect);
    shotCam.userData.shutter=shot.shutter||60;
    shotCam.aspect=width/height;
    if(screen.width===width&&screen.height===height)return;
    screen.width=width;screen.height=height;
    if(filmSize)resize();
  }
  function setFlight(on){
    aerialOn=on;flightAge=0;keys.clear();releaseStick();
    $('pLook').textContent=player?'望主角':'望前方';
    $('pAir').hidden=!on;dirty=true;
  }
  function launch(){
    if(!walkReturn?.entry||visibilityBusy())return;
    checkpoint();
    const f=editPose(),p=walkReturn.entry.camera;if(!f)return;
    f.eye.set(p.x,p.y,p.z);aimAngles(f,p.pan*180/Math.PI,p.tilt*180/Math.PI);
    f.bank=0;pinSelect(0);dirty=true;checkpoint();
  }
  function pointLens(down){
    if(visibilityBusy()||!walkReturn?.entry)return;
    checkpoint();
    const f=editPose();if(!f)return;
    const a=walkReturn.entry.actor;
    if(down)aimAngles(f,angles(f)[0],-89.9);
    else{
      f.aim.set(a.x,a.y+1.18,a.z);
      if(!player)f.aim.addScaledVector(walkReturn.dir,2.5);
      f.manual=false
    }
    f.bank=0;pinSelect(0);dirty=true;checkpoint();
  }
  const links={pPng:'snapCam',pExit:'closeLarge',pPlay:'rehearse',pScene:'openReel',pSave:'saveProject',pKey:'keyToggle',pUndo:'camUndo',pRedo:'camRedo'};
  for(const [id,source] of Object.entries(links))$(id).onclick=()=>$(source).click();
  $('pStart').onclick=()=>{if(!visibilityBusy())seekTo(0)};
  $('pFull').onclick=()=>{
    if(!studio.classList.contains('large'))$('bigCam').click();
    else{advancedUI(false);studio.classList.toggle('big')}
    placeControls();resize();
  };
  const planBtn=document.createElement('button');planBtn.textContent='平面圖';
  planBtn.onclick=()=>$('bigCam').click();$('playRow').append(planBtn);
  const placement=mountSpawn({actors:()=>cast,pick:()=>pickShotPoint(T,scene,cineCam),notify:notifyShot,
    ready:()=>!staged&&!visibilityBusy(),place:(p,{x,z})=>{
      if(actorLock||trackFlags[p.id]?.locked||p.seat)return '請先解鎖及站起身';
      if(!canWalk(x,z,true))return '請對準可行走位置';
      if(events.some(e=>e.actor===p.id))return '呢個角色已有錄製動作，請揀其他角色或新分鏡';
      checkpoint();if(!p.rig)fetchActor(p);
      trackFlags={...trackFlags,[p.id]:{...trackFlags[p.id],off:false}};
      const role={id:p.id,layer:p.id,value:{...eventPose([],p,0),x,y:-z,ride:null},hold:false};
      if(parkedStage?.id===p.id)parkedStage=null;
      staticRoles={...staticRoles,[p.id]:role};dirty=true;checkpoint();updateCameraUI()
    }});
  const motionPanel=mountShotMotion({
    read:()=>shotMove,
    write:(o,begin)=>{if(begin)checkpoint();shotMove=o;dirty=true;queueCheckpoint(360)},
    pick:()=>pickShotPoint(T,scene,cineCam),
    prepare:()=>{if(visibilityBusy())return false;if(selectedEvent||stageSnapshot())arm(null)},
    notify:notifyShot
  });
  $('pHome').onclick=launch;$('pLook').onclick=()=>pointLens(false);$('pDownView').onclick=()=>pointLens(true);
  // Keep host-specific timeline operations in the expanded editor.
  function advancedUI(on){
    studio.classList.remove('big');studio.classList.toggle('detailed',on);
    $('pAdvanced').setAttribute('aria-expanded',String(on));
    $('pAdvanced').textContent=on?'返回取景':'進階';
    if(!on)focusGuide.open=false;
    dirty=true;
  }
  $('pAdvanced').onclick=()=>advancedUI(!studio.classList.contains('detailed'));
  $('pEye').onclick=()=>{advancedUI(true);if($('peoplePanel').hidden)$('peopleButton').click()};
  const eventControls=mountEventTracks({stage:monitor,actors:()=>cast,
    events:()=>events.map(e=>({id:e.id,actor:e.actor,start:e.start,end:e.end,total:timeline()})),
    jump:id=>{const e=events.find(c=>c.id===id);if(e){arm(null);seekTo(e.start/timeline())}},
    assign:(id,who)=>{
      const e=events.find(c=>c.id===id);if(!e||visibilityBusy())return;
      arm(null);selectedEvent=e;changeClipActor({target:{value:who,blur(){}}});paintEvents();updateCameraUI()
    },
    select:p=>{
      if(visibilityBusy())return;
      if(p&&(actorLock||blocked(p.id)||p.seat))return notifyShot('請先顯示角色、解鎖同企起身');
      if(p&&!p.rig)fetchActor(p);
      releaseFrame();arm(p);updateCameraUI()
    },
    record:()=>requestRecord(),clips:()=>{advancedUI(true);paintEvents()},
    changeShutter:n=>{checkpoint();shutterSpeed=n;dirty=true;checkpoint();saveProject()}
  });
  $('pMovie').onclick=()=>{if(!countdown&&!rec&&!movement){arm(null);selectedEvent=null}requestRecord()};
  $('pLock').onclick=()=>{$('lockActors').click();dirty=true};
  $('pFX').onclick=()=>{advancedUI(true);$('newFx').click()};
  $('pSec').max=3600;$('pSec').step=.01;
  $('pSec').onchange=e=>{checkpoint();resizeTimeline(+e.target.value,true);dirty=true;checkpoint()};
  for(const [id,source] of Object.entries({pIn:'setIn',pOut:'setOut',pClear:'allTime'}))$(id).onclick=()=>{$(source).click();dirty=true};
  const compact=$('pGrid');
  compact.onpointerdown=e=>{compact.setPointerCapture(e.pointerId);compact.onpointermove(e)};
  compact.onpointermove=e=>{
    if(!compact.hasPointerCapture(e.pointerId)||rec||countdown||movement||reelBusy)return;
    const b=compact.getBoundingClientRect();magneticSeek((e.clientX-b.left)/Math.max(b.width,1),b.width);
  };
  let markStamp='';
  function drawSummary(total){
    const lanes=[frames,focusKeys,events,lightClips].map(list=>list.map(k=>[k.at??k.start,k.end]));
    const stamp=JSON.stringify([total,lanes,events.map(e=>[e.id,e.actor])]);if(markStamp===stamp)return;
    markStamp=stamp;$('pMarks').replaceChildren();compact.style.setProperty('--sep',100*Math.max(1,Math.ceil(total/12))/total+'%');
    lanes.forEach((lane,i)=>lane.forEach(([start,end],j)=>{
      const el=document.createElement('i');
      el.style.setProperty('--tone',['#ffcc73','#b2cdf9','#46b8a6','#fa997e'][i]);
      el.style.left=100*start/total+'%';el.style.top=12.5+i*25+'%';
      if(i>1){el.className='event';el.style.width=100*(end-start)/total+'%'}
      if(i===2)bindEventDrag(el,compact,events[j],total);
      $('pMarks').append(el);
    }));
  }
  function updateCameraUI(){
    const busy=visibilityBusy();
    syncFormat(filmAspect,busy);
    eventControls.sync({active:movement?.p.id??armed?.id,busy,locked:actorLock,shutterSpeed,
      recording:movement?'停止':countdown&&armed?'取消':null});
    for(const [id,source] of Object.entries(links))$(id).disabled=$(source).disabled;
    for(const id of ['pStart','pDrone','pHome','pLook','pDownView'])$(id).disabled=busy;
    $('pPlay').textContent=playing?'Ⅱ':'▶';
    $('pKey').textContent=$('keyToggle').textContent.includes('刪幀')?'◆ 刪幀':'◇ 加幀';
    const at=Math.max(0,positionTime());
    const total=timeline(),frame=Math.floor(at*30+1e-6);
    $('pLine').style.left=100*at/total+'%';$('pRange').style.left=100*inTime/total+'%';$('pRange').style.right=100*(1-(outTime??total)/total)+'%';
    if(!playing)drawSummary(total);
    if(document.activeElement!==$('pSec'))$('pSec').value=+total.toFixed(2);
    $('pEye').querySelector('span').textContent=$('peopleButton').querySelector('span').textContent;
    $('pLock').setAttribute('aria-pressed',String(actorLock));$('pLock').textContent=actorLock?'解鎖':'鎖人';
    $('pActor').disabled=busy||actorLock;
    for(const id of ['pSec','pEye','pLock','pFX','pIn','pOut','pClear'])$(id).disabled=busy;
    $('pMovie').textContent=countdown?'取消':rec||movement?'停止':'匯出影片';
    $('pMovie').disabled=!!(playing&&!movement&&!rec);
    $('pStatus').textContent=$('liveBadge').textContent;
    $('pTC').textContent=[Math.floor(frame/30),frame%30].map(v=>(''+v).padStart(2,'0')).join(':');
    if(aerialOn)$('pHeight').textContent='相對高度 '+(cineCam.position.y-walkReturn.entry.actor.y).toFixed(1)+' m';
  }
  function toggleCam(on,entering=false){
    if(!on){keepLens();eventControls.show(false)}
    closeLights();stopChase();if(!on)applyLamps(lighting);
    if(quickPlan)quickMode(false);
    if(on&&camera.userData.focus&&!studioOn)changeFocus();
    if(on&&!entering&&(seatMotion||exchange||pressTime||drinkTime)){notifyShot('等動作完成再開攝影機');return}
    if(!on){
      cancelCount();
      if(playing){const cut=playFraction();stopShot();seekTo(cut)}
      checkpoint();saveProject();dock(false);positionActors([],0);
      placement.close();motionPanel.close();setFlight(false);advancedUI(false);studio.classList.remove('big');
      if(walkReturn?.state)restoreScene(walkReturn.state);
    }
    if(on&&!studioOn){
      worldBefore=null;worldPast.length=worldFuture.length=0;
      if(player){gait=0;placeActor(player)}
      const lens=walkCamera();
      const at=camera.position.clone();
      walkReturn=at.lengthSq()>1e-8?{at,forward:camera.getWorldDirection(new T.Vector3()),eye:lens.position.clone(),dir:lens.getWorldDirection(new T.Vector3()),fov:standardFov,label:overview?'步行':caption.textContent}:null;
      if(walkReturn){
        const {dir,eye}=walkReturn,z=player?-player.y:at.z;
        const actor={x:player?.x??at.x,y:streetLevel(z,player?.x??at.x),z};
        const view={x:eye.x,y:eye.y,z:eye.z,pan:Math.atan2(dir.x,-dir.z),tilt:Math.asin(T.MathUtils.clamp(dir.y,-1,1)),mm:10.125/Math.tan(lens.fov*Math.PI/360)};
        walkReturn.entry=cameraOrigin(actor,overview?null:view,{range:1.8,pan:view.pan});
        walkReturn.state=sceneState();
      }
    }
    releaseStick();pointers.clear();
    camDrag=null;swivel=null;keys.clear();

    if(playing)stopShot();
    actorVisibility(on?trackFlags:{});
    focusGuide.open=false;
    (on?$('monitor'):host).append(focusGuide);
    studioOn=on;studio.hidden=!on;document.body.toggleAttribute('data-studio',on);
    if(on){
      if(!draftCamera&&!frames.length){
        resetFrames();
      }
      if(mobile)studio.classList.add('large');
      makeMarks();previewCtx=film.getContext('2d',{alpha:false});setupLens();pinSelect(0);
      choose('plan');center.copy(pos(0,3.025,0));span=1.03;orbit();
    }else{
      pinLayer.visible=false;studio.classList.remove('large');
      gl.style.cursor='';studio.scrollTop=0;
      if(walkReturn){
        const {at,forward,fov,label}=walkReturn;
        const here=subject().seat||player?.ride?at:player?safeSpot(pos(player.x,player.y,at.y)):safeSpot(at);playerUI();
        choose(player||visitor.seat?'resumeActor':'walk',[here,here.clone().add(forward),label,fov]);
      }else choose('front');
      if(document.activeElement?.closest?.('#studio'))document.activeElement.blur();
      if(new URLSearchParams(window.location.search).get('view')==='cinema'){
        const url=new URL(window.location.href);url.searchParams.delete('view');
        history.replaceState(null,'',url.pathname+url.search+url.hash);
      }
    }
    placeControls();resize();
  }
  let shotToast,recordTimer,deadline=0;
  function notifyShot(message){
    clearTimeout(shotToast);$('shotNote').textContent=message;
    shotToast=setTimeout(()=>$('shotNote').textContent='',3200);
  }
  function renderMain(){
    if(!overview){renderFocused(walkCamera(),player?0:camera.userData.focus);return}
    const masked=[...overheadOnly,strip,quickPlan?null:garlands].filter(o=>o?.visible);
    try{
      masked.forEach(o=>o.visible=false);
      fill.visible=true;
      renderer.render(scene,overhead);
    }finally{
      fill.visible=false;
      masked.forEach(o=>o.visible=true);
    }
  }
  // BEGIN PostOfficeCam/still.mjs
// Still-only pass on an sRGB ImageData copy. Three luminance rows keep
// the neighbours unmodified without allocating a second full-size image.
function enhanceStill({width:w,height:h,data}) {
  if (!Number.isSafeInteger(w) || !Number.isSafeInteger(h) || w<1 || h<1 ||
      !(data instanceof Uint8ClampedArray) || data.length!==4*w*h)
    throw new TypeError('Expected 8-bit RGBA image data');
  let above=new Float32Array(w), row=new Float32Array(w), below=new Float32Array(w);
  function read(y,dst) {
    for(let x=0,i=y*w*4;x<w;x++,i+=4)
      dst[x]=(54*data[i]+183*data[i+1]+19*data[i+2])/256;
  }
  read(0,row);
  above.set(row);
  for(let y=0;y<h;y++){
    if(y+1<h) read(y+1,below);
    else below.set(row);
    for(let x=0,i=y*w*4;x<w;x++,i+=4){
      if(!data[i+3]) continue;
      const l=row[x], t=l/255;
      const local=(above[x]+below[x]+row[x?x-1:x]+row[x+1<w?x+1:x])*.25;
      const diff=l-local;
      // Lift deep shadows and roll off bright surfaces. Limit detail on
      // high-contrast silhouettes, lettering and specular edges.
      const detail=.65*diff/(1+diff*diff/324);
      const tone=4*t*(1-t)*(12-18*t);
      const gain=.052*4*t*(1-t);
      for(let c=i;c<i+3;c++) data[c]+=tone+detail+(data[c]-l)*gain;
    }
    const spare=above;above=row;row=below;below=spare;
  }
}

// File-only Web Share keeps the system's image actions available. There is no
// browser API for selecting a Photos destination on the user's behalf.
function photoDestination(nav, FileType=File){
  const make=(blob,name)=>new FileType([blob],name,{type:'image/png'});
  const accepts=file=>{try{return !!nav.canShare?.({files:[file]})}catch{return false}};
  if(typeof nav.share!=='function'||!accepts(make(new Uint8Array([0]),'photo.png')))return null;
  let busy=false;
  return async function send(canvas,name){
    if(busy)return 'busy';
    busy=true;
    try{
      const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/png'));
      if(!blob)return 'failed';
      const file=make(blob,name);
      if(!accepts(file))return 'unsupported';
      const share=async()=>{
        try{await nav.share({files:[file]});return 'shared'}
        catch(error){return error.name==='AbortError'?'cancelled':error.name==='NotAllowedError'?'retry':'failed'}
      };
      const result=await share();
      // The OS can expire the tap during a slow render. Retry the exact PNG.
      return result==='retry'?share:result;
    }catch{return 'failed'}
    finally{busy=false}
  };
}
  // END PostOfficeCam/still.mjs
  const stillControls=[$('enhanceWalk'),$('enhanceCam')];
  let stillEnhancement=false;
  for(const control of stillControls)control.onclick=()=>{
    stillEnhancement=!stillEnhancement;
    for(const b of stillControls)b.setAttribute('aria-pressed',String(stillEnhancement));
    notifyShot(stillEnhancement?'相片增強已開 · 只套用到截圖':'相片增強已關 · 保留原圖');
  };
  const sendPhoto=photoDestination(navigator);
  const photoButtons=[];
  let savingPhoto=false;
  if(sendPhoto){
    for(const [anchor,id] of [['pPng','pPhotos'],['snapWalk','savePhotosWalk']]){
      const button=document.createElement('button');
      button.type='button';button.id=id;button.textContent='存相';
      button.title='開啟系統分享選單，選擇「儲存影像」';
      button.setAttribute('aria-label','存相到相簿');
      button.onclick=()=>captureStill(true);
      $(anchor).after(button);photoButtons.push(button);
    }
    const app=document.createElement('button');app.dataset.app='photos';
    app.innerHTML='<svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="9" cy="9" r="2"/><path d="m4 17 5-4 3 2 4-5 5 7"/></svg>存相';
    app.onclick=()=>{showPhone(false);captureStill(true)};
    $('pApps').append(app);photoButtons.push(app);
  }
  async function shareStill(send){
    if(savingPhoto)return;
    savingPhoto=true;
    for(const b of photoButtons)b.disabled=true;
    dismissPhotoRetry();
    try{
      const result=await send();
      if(typeof result==='function'){
        $('photoRetry').hidden=false;
        $('retryPhoto').onclick=()=>shareStill(result);
      }else if(result==='failed'||result==='unsupported'||result==='retry'){
        notifyShot('未能開啟系統分享，請用截圖。未有下載檔案。');
      }
    }finally{
      savingPhoto=false;
      for(const b of photoButtons)b.disabled=false;
    }
  }
  function dismissPhotoRetry(){$('photoRetry').hidden=true;$('retryPhoto').onclick=null}
  $('cancelPhoto').onclick=dismissPhotoRetry;
  function captureStill(toPhotos=false){
    if(savingPhoto)return;
    dismissPhotoRetry();
    const output=document.createElement('canvas');
    const pic=output.getContext('2d',{alpha:false});
    try{
      if(studioOn&&!playing&&!reelBusy&&!countdown){
        const high=!mobile&&Math.min(renderer.capabilities.maxTextureSize,ctx.getParameter(ctx.MAX_RENDERBUFFER_SIZE))>=3840;
        const {width,height}=frameSize(filmAspect,high?3840:1920);
        const ratio=renderer.getPixelRatio(),size=renderer.getSize(new T.Vector2());
        try{
          renderer.setDrawingBufferSize(width,height,1);
          renderMonitor(true);
          output.width=gl.width;output.height=gl.height;pic.drawImage(gl,0,0);
        }finally{
          renderer.setDrawingBufferSize(size.x,size.y,ratio);
          if(focusRT&&focusRT.width===width)focusRT.setSize(1,1);
          dirty=true;
        }
      }else if(studioOn){
        output.width=film.width;output.height=film.height;pic.drawImage(film,0,0);
      }else{
        renderMain();
        output.width=gl.width;output.height=gl.height;pic.drawImage(gl,0,0);
      }
      const a=document.createElement('a');
      // Work only on the detached photo, after restoring the live renderer.
      if(stillEnhancement){
        const pixels=pic.getImageData(0,0,output.width,output.height);
        enhanceStill(pixels);
        pic.putImageData(pixels,0,0);
      }
      const enhanced=stillEnhancement;
      a.download='FM1-'+(studioOn?'Camera':'View')+(enhanced?'-Enhanced-':'-')+Date.now()+'.png';
      if(toPhotos===true && sendPhoto){
        shareStill(()=>sendPhoto(output,a.download));
        dirty=true;return;
      }
      if(mobile){
        output.toBlob(blob=>blob?reviewFile(blob,a.download):notifyShot('請再試一次'),'image/png');
        dirty=true;return;
      }
      output.toBlob(blob=>{
        if(!blob)return notifyShot('截圖失敗，請再試一次。');
        a.href=URL.createObjectURL(blob);
        document.body.append(a);a.click();a.remove();
        setTimeout(()=>URL.revokeObjectURL(a.href),30000);
        notifyShot((enhanced?'已匯出增強 PNG · ':'已匯出 PNG · ')+output.width+' × '+output.height);
      },'image/png');
    }catch{notifyShot('截圖失敗，請再試一次。')}
    dirty=true;
  }
  film.addEventListener('wheel',e=>{
    e.preventDefault();e.stopPropagation();
    if(e.shiftKey&&e.metaKey){changeAperture(e);return}
    if(e.shiftKey){changeFocus(e.deltaY||e.deltaX);return}
    if(staged||(playing&&!live&&!rec)||!e.deltaY)return;
    const delta=T.MathUtils.clamp(e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?160:1),-180,180);
    const f=rec?{mm:10.125/Math.tan(T.MathUtils.degToRad(cineCam.fov/2))}:live?currentCamera():editPose();if(!f)return;
    const mm=T.MathUtils.clamp(Math.round(f.mm*Math.exp(-delta*.002)*10)/10,8,300);
    if(live||rec)takeLens(mm);
    else setChannel('mm',mm);
    $('lensRead').textContent=mm.toFixed(1)+' mm';
  },{passive:false});
  $('snapCam').title='暫停時儲存 '+(mobile?'1080p':'最高 4K')+' PNG';
  $('snapWalk').onclick=$('snapCam').onclick=()=>captureStill();
  function finishClip(r){
    if(!r||rec!==r)return;
    const end=!live;
    step=1;
    if(end){showTime(playFraction(1));if(r.finish&&!r.scripted)renderMonitor()}
    stopShot();
    if(end)seekTo(playFraction(1));
  }
  // MP4 BEGIN
  // Minimal non-fragmented MP4 (H.264 + AAC) writer, so the default export never
  // needs a second FFmpeg pass after the last frame. Samples are moved into Blobs
  // every few MB to keep the JS heap flat on long shots.
  function mp4Writer(width=1280,height=720,priming=0){
    const video=[],audio=[],stores={v:{list:video,pending:[],size:0},a:{list:audio,pending:[],size:0}};
    let avcC,asc,color;
    const copy=data=>{const b=new Uint8Array(data.byteLength);b.set(ArrayBuffer.isView(data)?new Uint8Array(data.buffer,data.byteOffset,data.byteLength):new Uint8Array(data));return b};
    function add(kind,chunk){
      const bytes=new Uint8Array(chunk.byteLength);chunk.copyTo(bytes);
      const store=stores[kind];
      store.list.push({size:bytes.length,key:chunk.type==='key',at:Math.max(0,chunk.timestamp),data:null});
      store.pending.push(bytes);store.size+=bytes.length;
      if(store.size>4<<20)spill(store);
    }
    function spill(store){
      if(!store.pending.length)return;
      const whole=new Blob(store.pending),first=store.list.length-store.pending.length;
      let at=0;
      for(let i=first;i<store.list.length;i++){store.list[i].data=whole.slice(at,at+store.list[i].size);at+=store.list[i].size}
      store.pending=[];store.size=0;
    }
    const u8=(...a)=>Uint8Array.from(a),u16=n=>u8(n>>>8&255,n&255),u32=n=>u8(n>>>24&255,n>>>16&255,n>>>8&255,n&255);
    const text=t=>Uint8Array.from(t,c=>c.charCodeAt(0));
    function join(parts){
      const out=new Uint8Array(parts.reduce((n,p)=>n+p.length,0));
      let at=0;for(const p of parts){out.set(p,at);at+=p.length}
      return out;
    }
    const box=(name,...parts)=>{const body=join(parts);return join([u32(body.length+8),text(name),body])};
    const full=(name,flags,...parts)=>box(name,u32(flags),...parts);
    const table=(name,rows,...head)=>{
      const flat=rows.flat(),out=new Uint8Array(flat.length*4),view=new DataView(out.buffer);
      flat.forEach((n,i)=>view.setUint32(i*4,n));
      return full(name,0,...head,u32(rows.length),out);
    };
    const matrix=join([u32(0x10000),u32(0),u32(0),u32(0),u32(0x10000),u32(0),u32(0),u32(0),u32(0x40000000)]);
    const runs=values=>values.reduce((out,v)=>{const l=out.at(-1);if(l&&l[1]===v)l[0]++;else out.push([1,v]);return out},[]);
    function trak(id,list,scale,end,chunks,isVideo){
      const ticks=list.map(x=>Math.round(x.at*scale/1e6));
      const durations=ticks.map((t,i)=>(ticks[i+1]??Math.max(t+1,Math.min(end,isVideo?end:t+1024)))-t);
      if(durations.some(d=>d<=0))throw Error('畫格次序錯誤');
      const length=durations.reduce((a,b)=>a+b,0);
      // The edit list skips the AAC encoder's lead-in and trims its tail to the picture.
      const skip=!isVideo&&priming&&length>priming?priming:0;
      const shown=skip?Math.min(Math.round((length-skip)*1000/scale),Math.round(end*1000/scale)):Math.round(length*1000/scale);
      const descriptor=(tag,...parts)=>{const body=join(parts);return join([u8(tag,body.length),body])};
      const entry=isVideo?
        box('avc1',u8(0,0,0,0,0,0),u16(1),new Uint8Array(16),u16(width),u16(height),u32(0x480000),u32(0x480000),u32(0),u16(1),new Uint8Array(32),u16(24),u16(0xffff),box('avcC',avcC),
          ...(color?[box('colr',text('nclx'),u16(color[0]),u16(color[1]),u16(color[2]),u8(color[3]?128:0))]:[])):
        box('mp4a',u8(0,0,0,0,0,0),u16(1),u32(0),u32(0),u16(1),u16(16),u32(0),u32(48000*65536),
          full('esds',0,descriptor(3,u16(id),u8(0),descriptor(4,u8(0x40,0x15,0,0,0),u32(128000),u32(128000),descriptor(5,asc)),descriptor(6,u8(2)))));
      const counts=chunks.map((c,i)=>[i+1,c.count,1]).filter((r,i,a)=>!i||r[1]!==a[i-1][1]);
      return box('trak',
        full('tkhd',3,u32(0),u32(0),u32(id),u32(0),u32(shown),u32(0),u32(0),u16(0),u16(0),u16(isVideo?0:0x100),u16(0),matrix,u32(isVideo?width*65536:0),u32(isVideo?height*65536:0)),
        ...(skip?[box('edts',full('elst',0,u32(1),u32(shown),u32(skip),u32(0x10000)))]:[]),
        box('mdia',
          full('mdhd',0,u32(0),u32(0),u32(scale),u32(length),u16(0x55c4),u16(0)),
          full('hdlr',0,u32(0),text(isVideo?'vide':'soun'),u32(0),u32(0),u32(0),text('FM1\0')),
          box('minf',
            isVideo?full('vmhd',1,u32(0),u32(0)):full('smhd',0,u32(0)),
            box('dinf',full('dref',0,u32(1),full('url ',1))),
            box('stbl',
              full('stsd',0,u32(1),entry),
              table('stts',runs(durations)),
              ...(isVideo?[table('stss',list.flatMap((x,i)=>x.key?[[i+1]]:[]))]:[]),
              table('stsc',counts),
              full('stsz',0,u32(0),u32(list.length),join(list.map(x=>u32(x.size)))),
              table('stco',chunks.map(c=>[c.offset]))))));
    }
    return {
      video(chunk,meta){
        const config=meta?.decoderConfig;
        if(config?.description)avcC=copy(config.description);
        const c=config?.colorSpace;
        if(c?.primaries&&c.transfer&&c.matrix){
          const code={bt709:1,bt470bg:5,smpte170m:6,'iec61966-2-1':13,rgb:0};
          if([c.primaries,c.transfer,c.matrix].every(v=>v in code))color=[code[c.primaries],code[c.transfer],code[c.matrix],c.fullRange];
        }
        add('v',chunk);
      },
      audio(chunk,meta){
        if(meta?.decoderConfig?.description)asc=copy(meta.decoderConfig.description);
        add('a',chunk);
      },
      get frames(){return video.length},
      file(ms){
        if(!video.length||!avcC||!video[0].key||audio.length&&!asc)throw Error('影片資料不完整');
        spill(stores.v);spill(stores.a);
        const videoEnd=Math.round(ms*90),audioEnd=Math.round(ms*48);
        // Interleave one-second chunks.
        const order=[],vChunks=[],aChunks=[];
        let v=0,a=0,size=0;
        for(let limit=1e6;v<video.length||a<audio.length;limit+=1e6){
          for(const [list,chunks,isVideo] of [[video,vChunks,true],[audio,aChunks,false]]){
            let i=isVideo?v:a;const first=i,offset=size;
            while(i<list.length&&list[i].at<limit){order.push(list[i].data);size+=list[i].size;i++}
            if(i>first)chunks.push({offset,count:i-first});
            if(isVideo)v=i;else a=i;
          }
        }
        if(size>0xf0000000)throw Error('影片太大，請分段匯出');
        const ftyp=box('ftyp',text('isom'),u32(512),text('isomiso2avc1mp41'));
        const moov=base=>{
          const shift=chunks=>chunks.map(c=>({...c,offset:c.offset+base}));
          return box('moov',
            full('mvhd',0,u32(0),u32(0),u32(1000),u32(Math.round(ms)),u32(0x10000),u16(0x100),u16(0),u32(0),u32(0),matrix,new Uint8Array(24),u32(audio.length?3:2)),
            trak(1,video,90000,videoEnd,shift(vChunks),true),
            ...(audio.length?[trak(2,audio,48000,audioEnd,shift(aChunks),false)]:[]));
        };
        const base=ftyp.length+moov(0).length+8;
        return new Blob([ftyp,moov(base),u32(size+8),text('mdat'),...order],{type:'video/mp4;codecs=avc1.4D401F'+(audio.length?',mp4a.40.2':'')});
      }
    };
  }
  // MP4 END
  const codecs={
    mp4:{video:{codec:'avc1.4D401F',width:1280,height:720,framerate:30,bitrate:8000000,latencyMode:'realtime',avc:{format:'avc'}},
      audio:{codec:'mp4a.40.2',numberOfChannels:1,sampleRate:48000,bitrate:128000}},
    webm:{video:{codec:'vp8',width:1280,height:720,framerate:30,bitrate:6200000,latencyMode:'realtime'},
      audio:{codec:'opus',numberOfChannels:1,sampleRate:48000,bitrate:64000}}
  };
  // Probed once up front because R recording has to choose a format synchronously.
  const nativeMP4={video:false,audio:false};
  const nativeProbe=Promise.all(['video','audio'].map(async kind=>{
    try{
      const api=kind==='video'?window.VideoEncoder:window.AudioEncoder;
      nativeMP4[kind]=!!(await api.isConfigSupported(codecs.mp4[kind])).supported;
    }catch{}
  }));
  // Collects encoder output for either container.
  function movieWriter(format,source=film){
    if(format==='mp4'){
      // Apple's AAC encoder adds 2112 samples of lead-in. Other platforms are unmeasured.
      const file=mp4Writer(source.width,source.height,/Mac|iPhone|iPad/.test(navigator.userAgent)?2112:0);
      return {video:file.video,audio:file.audio,get frames(){return file.frames},file:ms=>file.file(ms)};
    }
    const packets=[];let frames=0,sound=false;
    const add=(track,chunk)=>{
      const bytes=new Uint8Array(chunk.byteLength);chunk.copyTo(bytes);
      packets.push({track,bytes,key:chunk.type==='key',at:Math.max(0,Math.round(chunk.timestamp/1000))});
    };
    return {video:c=>{frames++;add(1,c)},audio:c=>{sound=true;add(2,c)},get frames(){return frames},file:ms=>webmFile(packets,ms,sound,source)};
  }
  // Back-pressure without flush(): a mid-stream flush pads AAC and rewinds its timestamps.
  async function drain(encoder,limit){
    while(encoder.state==='configured'&&encoder.encodeQueueSize>limit)await new Promise(resolve=>setTimeout(resolve,4));
  }
  async function encodeRoomTone(encoder,from,ms,check){
    const pcm=bed.buffer.getChannelData(0),total=ms*48;
    for(let t=0;t<total;t+=960){
      check?.();
      const data=new Float32Array(Math.min(960,total-t));
      for(let i=0;i<data.length;i++)data[i]=.38*pcm[(from+((t+i)>>1))%pcm.length];
      const frame=new AudioData({format:'f32',numberOfChannels:1,numberOfFrames:data.length,sampleRate:48000,timestamp:Math.round(t*1e6/48000),data});
      try{encoder.encode(frame)}finally{frame.close()}
      await drain(encoder,100);
    }
    await encoder.flush();
  }
  // Frame timestamps follow the shot clock, independent of recorder startup latency.
  function webmFile(packets,ms,sound,source=film){
    const str=s=>new TextEncoder().encode(s);
    function num(n){
      const bytes=[];
      do{bytes.unshift(n%256);n=Math.floor(n/256)}while(n>0);
      return Uint8Array.from(bytes);
    }
    function tag(id,...payload){
      const b=new Blob(payload.map(x=>typeof x==='string'?str(x):typeof x==='number'?num(x):x));
      let length=1;while(b.size>=2**(length*7)-1)length++;
      return new Blob([num(id),num(2**(length*7)+b.size),b]);
    }
    function float(n){const buf=new ArrayBuffer(8);new DataView(buf).setFloat64(0,n);return buf}
    const head=tag(0x1a45dfa3,tag(0x4286,1),tag(0x42f7,1),tag(0x42f2,4),tag(0x42f3,8),tag(0x4282,'webm'),tag(0x4287,4),tag(0x4285,2));
    const info=tag(0x1549a966,tag(0x2ad7b1,1000000),tag(0x4489,float(ms)),tag(0x4d80,'FM1'),tag(0x5741,'FM1'));
    const tracks=[tag(0xae,tag(0xd7,1),tag(0x73c5,1),tag(0x83,1),tag(0x86,'V_VP8'),tag(0xe0,tag(0xb0,source.width),tag(0xba,source.height)))];
    if(sound){
      const opus=new Blob(['OpusHead',Uint8Array.of(1,1,56,1,128,187,0,0,0,0,0)]);
      tracks.push(tag(0xae,tag(0xd7,2),tag(0x73c5,2),tag(0x83,2),tag(0x86,'A_OPUS'),tag(0x63a2,opus),tag(0x56aa,6500000),tag(0x56bb,80000000),tag(0xe1,tag(0xb5,float(48000)),tag(0x9f,1))));
    }
    // Batch WebM SimpleBlocks. Thousands of tiny nested Blobs at stop time
    // put disproportionate pressure on the browser's Blob registry.
    packets.sort((a,b)=>a.at-b.at);
    const clusters=[];
    for(let i=0;i<packets.length;){
      const start=packets[i].at;
      let end=i,length=0;
      while(end<packets.length&&packets[end].at-start<2000){
        length+=9+packets[end++].bytes.length;
      }
      const bytes=new Uint8Array(length),view=new DataView(bytes.buffer);
      let at=0;
      for(;i<end;i++){
        const p=packets[i];
        bytes[at]=0xa3;
        view.setUint32(at+1,0x10000000+p.bytes.length+4);
        bytes[at+5]=128+p.track;
        view.setInt16(at+6,p.at-start);
        bytes[at+8]=p.key?128:0;
        bytes.set(p.bytes,at+9);at+=9+p.bytes.length;
        packets[i]=null;
      }
      clusters.push(tag(0x1f43b675,tag(0xe7,start),bytes));
    }
    packets.length=0;
    return new Blob([head,tag(0x18538067,info,tag(0x1654ae6b,...tracks),...clusters)],{type:'video/webm'});
  }
  async function saveMovie(blob,owner){
    saveClip.removeAttribute('href');saveClip.removeAttribute('download');
    saveClip.textContent='下載影片';saveClip.onclick=()=>reviewFile(blob,entry.name);
    saveClip.hidden=false;
    const entry={id:rid(),name:'FM1-'+Date.now()+(blob.type.includes('mp4')?'.mp4':'.webm'),at:Date.now()};
    try{
      await storeFile('put',entry.id,blob);
      (owner.takes??=[]).unshift(entry);
      if(!await persist())throw Error();
      if(project===owner&&studioOn){drawTakes();queueCheckpoint()}
      notifyShot('錄影已存到「分鏡板 › 片庫」');
      camMessage.textContent='已存本機 · 分鏡板 › 片庫';
    }catch{
      if(owner.takes)owner.takes=owner.takes.filter(t=>t!==entry);
      storeFile('delete',entry.id).catch(()=>{});
      notifyShot('影片未能儲存到片庫，請先下載。');
    }
  }
  function encodeShot(){
    const owner=project;
    const sound=airOn&&bed?.buffer,offset=ac?.currentTime||0;
    const format=nativeMP4.video&&(!sound||nativeMP4.audio)?'mp4':'webm',writer=movieWriter(format);
    let last=-1,failed=false,finishing=false;
    const error=()=>{
      if(failed)return;
      failed=true;notifyShot('編碼中斷，請再試。');
      queueMicrotask(()=>{if(rec===r)stopShot()});
    };
    const encoder=new VideoEncoder({output:writer.video,error});
    encoder.configure({...codecs[format].video,width:film.width,height:film.height});
    const r={
      scripted:rig.value!=='gimbal',
      nextTime(){return failed?1:Math.min(1,(last+1)/(seconds*30))},
      pushFrame(){
        const n=Math.min(Math.ceil(seconds*30)-1,Math.floor(step*seconds*30+.00001));
        if(n<=last||encoder.encodeQueueSize>5||failed)return;
        let frame;
        try{
          frame=new VideoFrame(film,{timestamp:Math.round(n*1000000/30)});
          encoder.encode(frame,{keyFrame:last<0||Math.floor(n/60)!==Math.floor(last/60)});last=n;
        }catch{error()}finally{frame?.close()}
      },
      async finish(){
        if(finishing)return;finishing=true;
        $('roll').disabled=true;$('roll').textContent='儲存中';
        const ms=Math.max(34,Math.round(seconds*step*1000));
        let audio;
        try{
          await encoder.flush();
          if(sound){
            audio=new AudioEncoder({output:writer.audio,error});
            audio.configure(codecs[format].audio);
            await encodeRoomTone(audio,Math.floor(offset*24000),ms);
          }
          if(failed||!writer.frames)throw Error('未收到畫格');
          encoder.close();audio?.close();
          await repaint();
          await saveMovie(writer.file(ms),owner);
        }catch{error()}finally{
          if(encoder.state!=='closed')encoder.close();
          if(audio&&audio.state!=='closed')audio.close();
          $('roll').disabled=false;$('roll').textContent='● 錄影';
        }
      }
    };
    step=0;r.pushFrame();rec=r;
    deadline=performance.now()+seconds*1000;
    if(!r.scripted)recordTimer=setTimeout(()=>finishClip(r),seconds*1000);
    $('roll').dataset.recording='true';saveClip.hidden=true;for(const b of airButtons)b.disabled=true;
  }
  function recordFilm(){
    const owner=project;
    if(rig.value!=='gimbal'&&!mobile&&/Chrome|Chromium/.test(navigator.userAgent)&&window.VideoEncoder&&window.AudioEncoder&&window.AudioData&&window.VideoFrame){
      try{encodeShot();return}catch{ /* use platform recorder */ }
    }
    if(!film.captureStream||!window.MediaRecorder)throw Error('呢個瀏覽器未支援錄影，請用新版 Safari 或 Chrome。');
    const withSound=airOn&&audioBus;
    const webm=withSound?'video/webm;codecs=vp8,opus':'video/webm;codecs=vp8';
    const types=[withSound?'video/mp4;codecs=avc1.42E01F,mp4a.40.2':'video/mp4;codecs=avc1.42E01F',webm,'video/webm','video/mp4'];
    const mime=types.find(m=>MediaRecorder.isTypeSupported(m));
    const capture=document.createElement('canvas');
    capture.width=film.width;capture.height=film.height;
    const video=capture.getContext('2d',{alpha:false,willReadFrequently:true});
    const stream=capture.captureStream(30),chunks=[];
    if(withSound)stream.addTrack(audioBus.stream.getAudioTracks()[0].clone());
    const r=new MediaRecorder(stream,{...(mime?{mimeType:mime}:{}),videoBitsPerSecond:6200000});
    r.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)};
    r.onstop=()=>{
      if(rec===r)stopShot();
      clearInterval(r.refresh);
      stream.getTracks().forEach(t=>t.stop());
      if(chunks.reduce((n,c)=>n+c.size,0)<512){
        notifyShot('未收到影片畫格，請再試。');return
      }
      const movie=new Blob(chunks,{type:r.mimeType||chunks[0].type});
      chunks.length=0;capture.width=capture.height=1;
      saveMovie(movie,owner);
    };
    r.pushFrame=()=>{
      video.drawImage(film,0,0);
      stream.getVideoTracks()[0]?.requestFrame?.();
    };
    r.onerror=()=>{if(rec===r)stopShot();notifyShot('錄影失敗，請再試。')};
    // Resolve the first WebGL readback before starting the media clock.
    rec=r;deadline=0;
    const warm=document.createElement('video');
    warm.muted=true;warm.playsInline=true;
    warm.srcObject=new MediaStream(stream.getVideoTracks());
    r.releaseWarmup=()=>{warm.onloadeddata=null;warm.pause();warm.srcObject=null};
    const begin=()=>{
      if(rec!==r||deadline)return;
      clearTimeout(recordTimer);
      r.releaseWarmup();
      try{r.start(1000)}catch{stopShot();notifyShot('未能啟動錄影。');return}
      deadline=performance.now()+seconds*1000;
      recordTimer=setTimeout(()=>finishClip(r),seconds*1000);
      r.pushFrame();dirty=true;
    };
    warm.onloadeddata=begin;
    recordTimer=setTimeout(begin,2000);
    warm.play().catch(()=>{if(rec===r&&!deadline)begin()});
    r.pushFrame();r.refresh=setInterval(r.pushFrame,100);
    $('roll').dataset.recording='true';
    saveClip.hidden=true;for(const b of airButtons)b.disabled=true;
  }
  function stopShot(){
    $('filmPoses').hidden=true;filmPoses.clear();
    clearTimeout(recordTimer);delete $('roll').dataset.recording;
    if(rec){
      const current=rec;clearInterval(current.refresh);
      current.pushFrame();
      if(current.finish)current.finish();
      else if(current.state!=='inactive')current.stop();
      else{current.releaseWarmup();current.stream.getTracks().forEach(t=>t.stop())}
      rec=null;for(const b of airButtons)b.disabled=false}
    if(takeMotion?.changed&&!live&&takeMotion.path.length>1){
      handheld=takeMotion.path;endHandheld();
    }
    if(movement)finishMovement();
    takeMotion=null;swivel=null;
    livePause=false;playing=false;keys.clear();releaseStick();monitor.removeAttribute("data-travel");freezeKeys(false);
    if(live){endHandheld();live=false;choose('plan');center.copy(pos(0,3.025,0));span=1.03;orbit()}
    $('rehearse').textContent='▶ 預覽';if(!$('roll').disabled)$('roll').textContent=armed?'● 動作':'● 錄影';
    for(const b of [rig,...pickButtons,$('duration'),$('camReset'),$('lens')])b.disabled=false;
    $('timecode').textContent='CAM 01';pinSelect(0);dirty=true;queueCheckpoint();
  }
  function runShot(record,rate=1,fromHead=false){
    closeLights();
    if(reelBusy)return;
    if(playing){const cut=playFraction();stopShot();seekTo(cut);return}
    if(staged&&!movement)arm(null);
    camDrag=null;if(!record&&!movement){keys.clear();swivel=null}wakeAir();
    const length=timeline();
    const whole=movement||fromHead;
    previewRate=record||movement?1:rate;
    originTime=whole?0:inTime;
    seconds=whole?length:Math.max(1/30,(outTime??length)-originTime);
    const start=(positionTime()-originTime)/seconds;
    startFraction=movement?movement.start/seconds:record||(!fromHead&&rig.value==='gimbal')?0:
      rate<0?(start>1e-7&&start<=1?start:1):(start>=0&&start<1-1e-7?start:0);
    seek=playFraction(startFraction);renderMonitor();if(record){try{recordFilm()}catch(e){camMessage.textContent=e.message;notifyShot(e.message);return}}
    elapsed=performance.now();step=startFraction;freezeKeys(true);
    takeMotion=record?{offset:new T.Vector3(),pan:0,tilt:0,path:[],changed:false}:null;
    playing=true;live=!fromHead&&!movement&&rig.value==='gimbal';if(!record&&!movement)releaseStick();monitor.toggleAttribute('data-travel',!live&&!record&&!movement);syncTotal();
    paintEvents();
    if(record){
      const available=cast.filter(p=>!blocked(p.id));
      for(const opt of $('filmActor').options)opt.disabled=blocked(opt.value);
      if(available.length){
        $('filmActor').value=(available.includes(player)?player:available[0]).id;$('filmActor').onchange();
      }
      $('filmPoses').hidden=actorLock||!available.length;
    }
    if(live){
      handheld=[];previewPose(playFraction(0));choose('inside',[canWalk(pins[0].x,pins[0].z,true)?pins[0]:safeSpot(pins[0]),pins[2],'Gimbal',60]);
      smoothP.copy(camera.position);aimQ.copy(camera.quaternion);
    }
    for(const b of [rig,...pickButtons,alt,$('duration'),$('camReset'),$('lens')])b.disabled=true;
    if(live){alt.disabled=false;alt.value=camera.position.y;$('altLabel').textContent='機位高度'}
    $('rehearse').textContent=record?'■ 停止':'Ⅱ 暫停';$('roll').textContent=record?'■ 準備中':'■ 停止';
    camMessage.textContent=movement?'第三身 · WASD 或搖桿行走，拖動畫面轉向 · R 停止':live?'用搖桿或 WASD 行走，拖曳轉頭。':'運鏡中 · 只會錄低取景窗內容';
    dirty=true;
  }
  function stepCam(dt,now){
    if(!playing||livePause||(rec&&!deadline))return;
    if(!elapsed)elapsed=now;
    step=T.MathUtils.clamp(startFraction+Math.max(0,now-elapsed)*previewRate/(1000*seconds),0,1);
    if(rec){
      const remaining=Math.max(0,(deadline-performance.now())/1000);
      // On a slow GPU a scripted move renders each frame once, in order.
      // Live handheld footage stays on the wall clock.
      step=rec.scripted?Math.min(1-remaining/seconds,rec.nextTime()):1-remaining/seconds;
      $('roll').textContent='■ 停止 '+((1-step)*seconds).toFixed(1)+'s';
    }
    if(live){
      smoothP.lerp(camera.position,1-Math.exp(-dt*11));aimQ.slerp(camera.quaternion,1-Math.exp(-dt*9));
      cineCam.position.copy(smoothP);cineCam.quaternion.copy(aimQ);sampleHandheld();
    }

    if(movement){
      step=Math.min(step,movement.end/seconds);
      advanceMotion(step*seconds);
      if(step*seconds>=movement.end-1e-7){const cut=playFraction();stopShot();seekTo(cut);return}
    }
    showTime(playFraction());
    $('timecode').textContent=(movement?'● '+movement.p.name+' ':rec?'● REC ':rateLabel(previewRate)+' ')+positionTime().toFixed(1)+' / '+timeline().toFixed(2)+' s';
    dirty=true;
    if(previewRate<0?step<=0:step>=1){
      const end=!live;
      if(rec){
        finishClip(rec);
      }else{const cut=playFraction();renderMonitor();stopShot();if(end)seekTo(cut)}
    }
  }
  pickButtons.forEach((b,i)=>b.onclick=()=>pinSelect(i));
  alt.oninput=()=>{if(live){camera.position.y=Number(alt.value);$('altValue').textContent=(+alt.value).toFixed(2)+' m';dirty=true;return}if(selectedPin<3){const y=+alt.value,i=selectedPin;if(!editPose())return;const v=pins[i];movePin(v,v.x,y,v.z);pinSelect(i)}};
  $('lens').onchange=()=>setChannel('mm',parseFloat($('lens').value));
  rig.onchange=()=>{resetTrim();syncTotal();pinSelect(0)};
  $('rehearse').title='Space / K 由播放頭播放或暫停 · J 倒播 · L 正播 · 連按 2× / 4×';
  $('rehearse').setAttribute('aria-keyshortcuts','Space J K L');
  $('rehearse').onclick=()=>{
    if(playing&&live&&!rec){
      livePause=!livePause;keys.clear();alt.disabled=livePause;
      if(!livePause){startFraction=step;elapsed=0}
      $('rehearse').textContent=livePause?'▶ 繼續':'Ⅱ 暫停';
      camMessage.textContent=livePause?'預覽已暫停，撳空白鍵繼續。':'拖取景窗轉鏡 · WASD 移動 · Q 降 E 升';
    }else if(playing&&!rec)seekTo(playFraction());
    else runShot(false);
  };$('roll').onclick=requestRecord;
  $('bigCam').onclick=()=>{
    if(mobile&&studio.classList.contains('large')&&!playing&&!countdown&&!reelBusy){quickMode(true);return}
    const big=studio.classList.toggle('large');
    $('bigCam').setAttribute('aria-label',big?'返回平面圖':'放大取景窗');
    placeControls();resize();studio.scrollTop=0;dirty=true;
  };
  $('camReset').onclick=()=>{if(cameraBlocked())return;resetTrim();resetFrames();toggleCam(true)};
  $('cinema').onclick=()=>openHome();$('closeCam').onclick=$('closeLarge').onclick=()=>toggleCam(false);
  pinLayer.visible=false;
  // REEL BEGIN
  // REEL BEGIN IMPLEMENTATION
  const drawer=$('reelDock'),screen=$('reelScreen'),outCtx=screen.getContext('2d',{alpha:false});
  const shotCam=new T.PerspectiveCamera(46,16/9,.012,40);
  const rid=()=>Date.now().toString(36)+Math.random().toString(36).slice(2,9);
  const freshReel=n=>({id:rid(),name:'分鏡板 '+String(n).padStart(2,'0'),shots:[]});
  let leaveAfterReel=false,reels=[],trash=[],project,editingShot=null,reelBusy=false,reelCancel=false,libraryMode=false,handheld=[],dragIndex=-1;
  let inTime=0,outTime=null,loadedSource=null;
  const clipStore=new Map(),boardKey='fm1-reels-41';
  const dbReady=new Promise(resolve=>{
    try{
      const req=indexedDB.open(boardKey,1);
      req.onupgradeneeded=()=>req.result.createObjectStore('files');
      req.onsuccess=()=>resolve(req.result);
      req.onerror=req.onblocked=()=>resolve(null);
    }catch{resolve(null)}
  });
  async function storeFile(op,key,data){
    const db=await dbReady;
    if(!db)throw Error('未能使用瀏覽器儲存空間');
    return new Promise((resolve,reject)=>{
      const tx=db.transaction('files',op==='get'?'readonly':'readwrite'),store=tx.objectStore('files');
      const req=op==='put'?store.put(data,key):store[op](key);
      tx.oncomplete=()=>resolve(req.result);
      tx.onabort=tx.onerror=()=>reject(Error('瀏覽器儲存空間不足'));
    });
  }
  const statusReel=text=>$('rStatus').textContent=text;
  // The actor tracks carry world-space samples in seconds. The editor
  // changes only the rendered rigs, keeping the walk layout independent.
  let events=[],armed=null,staged=null,movement=null,selectedEvent=null;
  let actorLock=false,parkedStage=null,staticRoles={};
  // Store rehearsals separately from recorded paths and the walking scene.
  function rememberRole(){
    if(!staged||movement||events.some(e=>e.actor===staged.p.id))return;
    const snap=stageSnapshot();
    snap.value.speed=0;snap.value.drive=0;
    staticRoles={...staticRoles,[snap.id]:snap};
  }
  function loadRoles(source){
    staged=null;
    parkedStage=source?.parkedStage??null;
    staticRoles={...source?.staticRoles};
    if(parkedStage&&!staticRoles[parkedStage.id])staticRoles[parkedStage.id]=parkedStage;
  }
  function actorVisibility(flags){
    resetBikes();
    for(const p of cast)if(p.ride&&roadBikes.has(p.ride.kind))showCycle(roadBikes.get(p.ride.kind),p.ride);
    for(const p of cast)if(p.rig)p.rig.visual.visible=!flags?.[p.id]?.off;
    if(holder?.id&&holder!==visitor&&!exchange)waterRoot.visible=!flags?.[holder.id]?.off;
    if(!holder&&!exchange&&!placed&&waterRoot.visible){
      waterRoot.visible=false;
      for(const {obj} of waterParts)obj.visible=true;
    }
  }
  function setActorLock(on){
    actorLock=on;
    const b=$('lockActors');
    b.setAttribute('aria-pressed',String(on));
    b.textContent=on?'角色已鎖':'鎖定角色';
    for(const id of ['eventTracks','addEvent','roleTools','rolePick','rateBar','filmPoses'])$(id).inert=on;
    studio.toggleAttribute('data-locked',on);
  }
  function toggleActorLock(){
    if(playing||countdown||reelBusy||quickPlan||editPointers.size)return notifyShot('請先停止播放、錄製或執位');
    checkpoint();
    if(!actorLock){
      if(staged)parkedStage=stageSnapshot();
      if(staged||selectedEvent||!rolePick.hidden)arm(null);
      setActorLock(true);
    }else{
      setActorLock(false);
      if(parkedStage&&!blocked(parkedStage.id))arm(catalog[parkedStage.id],parkedStage);
    }
    notifyShot(actorLock?'已鎖定角色 · 已錄動作照常播放':'已解鎖角色');
    dirty=true;saveProject();checkpoint();
  }
  $('lockActors').onclick=toggleActorLock;
  const visibilityBusy=()=>!!(playing||countdown||movement||rec||reelBusy||quickPlan);
  function changeVisibility(ids,visible){
    if(visibilityBusy()||editPointers.size)return notifyShot('請先停止播放、錄製或執位');
    const next=setActorVisibility(trackFlags,cast,ids,visible);
    if(next===trackFlags)return;
    checkpoint();
    trackFlags=next;
    if(!visible&&(ids.includes(staged?.p.id)||ids.includes(selectedEvent?.actor))){
      if(staged)parkedStage=stageSnapshot();
      arm(null);
    }
    actorVisibility(trackFlags);
    keys.clear();releaseStick();refreshRail();dirty=true;
    saveProject();checkpoint();
  }
  const syncPeople=mountActorVisibility({
    trigger:$('peopleButton'),panel:$('peoplePanel'),actors:cast,change:changeVisibility
  });

  $('pEye').innerHTML=$('peopleButton').innerHTML;
  const rolePick=$('rolePick'),tracks=$('eventTracks'),roleTools=$('roleTools');
  const copyEvents=list=>(list||[]).map(e=>({...e,curve:e.curve?.map(k=>({...k})),path:e.path.map(p=>({...p}))}));
  const layerOf=e=>e.actor;
  const posedActors=new Set();
  function eventPose(list,p,t){
    // Clip order can change after a drag or a pickup. Hold the first visible
    // source sample before the track starts, and the preceding clip in gaps.
    const e=heldEvent(list,t,p.id);
    if(!e)return {x:p.x,y:p.y,r:p.r,pose:p.pose,ride:p.ride,stride:0,gait:0};
    const path=e.path;
    t=sourceAt(e,Math.max(e.start,Math.min(e.end,t))).s;
    let lo=0,hi=path.length;
    while(hi-lo>1){const m=(lo+hi)>>1;if(path[m].t<=t)lo=m;else hi=m}
    const a=path[lo],b=path[hi]||a,u=a===b?0:T.MathUtils.clamp((t-a.t)/(b.t-a.t),0,1);
    const mix=k=>T.MathUtils.lerp(a[k]??0,b[k]??0,u);
    const joints=a.joints?.map((v,i)=>T.MathUtils.lerp(v,b.joints?.[i]??v,u));
    let chair=a.office;
    if(chair&&b.office){
      const mixChair=k=>T.MathUtils.lerp(chair[k]||0,b.office[k]||0,u);
      chair={x:mixChair('x'),y:mixChair('y'),r:wrapAngle(chair.r+angleDelta(chair.r,b.office.r)*u),roll:mixChair('roll')};
    }
    const bike=a.bikeKind?{bikeKind:a.bikeKind,bikeApproach:a.bikeApproach,bikeRelease:a.bikeRelease,
      bikeTime:a.bikeApproach&&!b.bikeApproach?a.bikeTime:mix('bikeTime')}:{};
    return {...bike,ride:sampleRide(a.ride,b.ride,u),parked:a.parked,office:chair,joints,seat:a.seat,drive:mix('drive'),sit:mix('sit'),origin:a.origin,goal:a.goal,carry:!!a.carry,sip:mix('sip'),press:mix('press'),button:a.button,bottle:a.bottle,x:mix('x'),y:mix('y'),r:a.r+((b.r-a.r+540)%360-180)*u,
      stride:mix('stride'),gait:mix('gait'),pose:a.pose};
  }
  function staticRole(list,stage){
    if(!stage||list?.some(e=>e.actor===stage.id))return null;
    return {p:catalog[stage.id],value:stage.value};
  }
  function positionActors(list,t,recording=null,flags=trackFlags,roles={}){
    actorVisibility(flags);
    let current=null,latest=-Infinity,firstChair=null;
    for(const e of list||[]){
      if(flags?.[e.actor]?.off||!e.path.at(-1)?.office)continue;
      if(e.start>t){
        if(e.path[0]?.office&&(!firstChair||e.start<firstChair.start))firstChair=e;
        continue;
      }
      if(e.start<latest)continue;
      const c=eventPose([e],catalog[e.actor],t).office;
      if(c){current=c;latest=e.start}
    }
    if(!current&&firstChair)current=eventPose(list,catalog[firstChair.actor],t).office;
    const seated=Object.values(roles).find(s=>s.value.seat==='chair'&&!list?.some(e=>e.actor===s.id));
    const next=recording?.value.office||current||seated?.value.office||office;
    if(visibleChair!==next)showChair(next);
    const parked=new Map();
    function collect(value,at){
      for(const [kind,q] of Object.entries(value?.parked||{})){
        if(roadBikes.has(kind)&&(!parked.has(kind)||at>=parked.get(kind).at))parked.set(kind,{at,q});
      }
    }
    for(const role of Object.values(roles))if(!flags?.[role.id]?.off&&!list?.some(e=>e.actor===role.id))collect(role.value,-Infinity);
    for(const e of list||[])if(e.start<=t&&!flags?.[e.actor]?.off&&e.path.at(-1)?.parked)
      collect(eventPose([e],catalog[e.actor],t),e.start);
    collect(recording?.value,Infinity);
    for(const [kind,{q}] of parked)showCycle(roadBikes.get(kind),q);
    for(const p of cast){
      const liveRole=recording?.p===p;
      const hasEvents=list?.some(e=>e.actor===p.id);
      const still=!hasEvents&&roles[p.id]?.value;
      if(flags?.[p.id]?.off||!liveRole&&!hasEvents&&!still){
        if(posedActors.delete(p))placeActor(p);
        continue;
      }
      const v=liveRole?recording.value:still||eventPose(list,p,t);
      placeActor({...p,...v,panel:v.button?new T.Vector3().fromArray(v.button):null},v.stride%1,v.gait);posedActors.add(p);
      if(v.carry&&p.rig)studioBottle(p.rig,v);
    }
    updateGate(0);
  }
  // Character takes use the playhead, never wrap back to IN. Intervals are
  // half-open, so the exact end of a take is free for the next one.
  function takeGap(p,at){
    if(actorLock||blocked(p.id))return null;
    let start=at,end=timeline();
    for(const clip of events){
      if(clip.actor!==p.id)continue;
      if(Math.abs(start-clip.end)<1e-7)start=clip.end;
      if(clip.end<=start)continue;
      if(clip.start<=start+1e-7)return null;
      end=Math.min(end,clip.start);
    }
    if(at>=inTime-1e-7&&outTime!=null&&at<outTime-1e-7)end=Math.min(end,outTime);
    return end-start>=1/30-1e-7?{start,end}:null;
  }
  function syncStagedPose(t){
    if(!staged||countdown||Math.abs(staged.at-t)<1e-7)return;
    staged.at=t;
    if(!events.some(e=>e.actor===staged.p.id))return;
    staged.value=eventPose(events,staged.p,t);
    staged.hold=true;
    $('actPose').value=staged.value.pose;
  }
  function stageSnapshot(){
    if(!staged||movement)return null;
    const {p,view,value}=staged;
    return {id:p.id,layer:staged.layer,hold:staged.hold,value:{...value,gait:staged.hold?value.gait:0},yaw:view.rotation.y,pitch:view.rotation.x};
  }
  function arm(p,restore=null,layer=restore?.layer){
    if(p&&(actorLock||blocked(p.id)))return;
    rememberRole();
    if(p&&!events.some(e=>e.actor===p.id))restore??=staticRoles[p.id];
    if(p&&parkedStage?.id===p.id){restore??=parkedStage;parkedStage=null}
    if(chosenLight)closeLights();
    keys.clear();releaseStick();swivel=null;filmTouches.clear();
    staged=null;monitor.toggleAttribute('data-follow',!!p);
    armed=p;roleTools.hidden=!p;rolePick.hidden=true;
    $('addEvent').textContent='＋ 加入事件';
    $('roll').textContent=p?'● 動作':'● 錄影';
    if(p){
      groupReset();
      $('roleName').value=p.id;delete $('actPose').dataset.last;
      const view=new T.PerspectiveCamera(59,16/9,.012,38);
      view.rotation.set(restore?.pitch??-.12,restore?.yaw??0,0,'YXZ');
      const at=positionTime(),value={...(restore?.value??eventPose(events,p,at))};
      staged={p,view,value,layer:p.id,at,hold:restore?!!restore.hold:events.some(e=>e.actor===p.id)};
      $('actPose').value=value.pose;
      if(!restore&&$('pEventTracks').hidden)notifyShot(mobile?'搖桿試位 · 拖動轉向 · 揀姿勢再錄動作':'WASD 試位 · 拖動轉向 · 0–5 姿勢 · R 錄動作');
    }
    selectedEvent=null;paintEvents();dirty=true;
  }
  for(const p of cast){
    for(const id of ['roleName','clipActor'])$(id).add(new Option(p.name,p.id));
    const b=document.createElement('button');b.textContent=p.name;
    b.onclick=()=>{
      if(playing||countdown||reelBusy)return;
      if(p.seat)return notifyShot('請先企返起身');
      if(!p.rig)fetchActor(p);
      arm(p);
    };
    rolePick.append(b);
  }
  $('roleName').onchange=ev=>{
    if(selectedEvent)return changeClipActor(ev);
    const p=catalog[ev.target.value];ev.target.blur();
    if(!p?.actor||p.seat||blocked(p.id)||playing||actorLock||countdown||reelBusy){
      ev.target.value=armed?.id||'';return;
    }
    checkpoint();if(!p.rig)fetchActor(p);
    arm(p);saveProject();checkpoint();
  };
  $('cameraTrack').onclick=()=>{if(!playing&&!countdown){arm(null);notifyShot('鏡頭軌 · R 錄影')}};
  $('addEvent').onclick=()=>{
    if(playing||countdown||reelBusy)return;
    if(actorLock)return;
    const show=rolePick.hidden;
    arm(null);rolePick.hidden=!show;
    $('addEvent').textContent=show?'取消':'＋ 加入事件';paintEvents();tracks.scrollTop=tracks.scrollHeight;
  };
  $('actDone').onclick=()=>{if(!playing){cancelCount();arm(null)}};
  const captureBox=$('motionBox'),video=$('motionVideo'),motionInfo=$('motionInfo'),motionRun=$('motionRun');
  let sourceURL='',jobId=0;
  $('motionOpen').onclick=()=>{
    if(!staged||playing||countdown||quickPlan||reelBusy)return;
    $('motionWho').textContent=staged.p.name;keys.clear();stopChase();captureBox.showModal();
  };
  $('motionClose').onclick=()=>captureBox.close();
  captureBox.onclose=()=>{
    ++jobId;video.pause();video.removeAttribute('src');video.load();video.hidden=true;
    URL.revokeObjectURL(sourceURL);sourceURL='';$('motionFile').value='';$('motionFile').disabled=false;
    motionRun.disabled=true;motionInfo.textContent='揀一段單人全身影片。原片只喺本機讀取。';
  };
  $('motionFile').onchange=e=>{
    const file=e.target.files[0];if(!file)return;
    URL.revokeObjectURL(sourceURL);sourceURL=URL.createObjectURL(file);
    video.hidden=false;video.src=sourceURL;motionRun.disabled=true;
    video.onloadedmetadata=()=>{
      if(!Number.isFinite(video.duration)||video.duration<.1){motionInfo.textContent='影片太短，請揀另一段。';return}
      $('motionFrom').value=0;$('motionTo').value=+Math.min(30,video.duration).toFixed(3);
      motionInfo.textContent='全長 '+video.duration.toFixed(2)+' 秒 · 每次最多 30 秒';
      motionRun.disabled=false;
    };
    video.onerror=()=>{if(sourceURL){motionInfo.textContent='瀏覽器讀唔到呢段影片，請試 MP4。';motionRun.disabled=true}};
  };
  function readFrame(t){
    return new Promise((resolve,reject)=>{
      if(Math.abs(video.currentTime-t)<.0001&&video.readyState>=2){resolve();return}
      const timer=setTimeout(()=>{video.onseeked=null;reject(Error('讀取影片逾時，請試較短嘅 MP4。'))},6500);
      video.onseeked=()=>{clearTimeout(timer);video.onseeked=null;resolve()};
      video.currentTime=t;
    });
  }
  motionRun.onclick=async()=>{
    if(!staged||!sourceURL||motionRun.disabled)return;
    const from=Math.max(0,+$('motionFrom').value),to=Math.min(video.duration,+$('motionTo').value);
    const start=positionTime(),len=to-from,end=start+len,p=staged.p,base=staged.value;
    if(len<.1||len>30.0001||end>3600){motionInfo.textContent='請選擇 0.1 至 30 秒內嘅片段。';return}
    if(events.some(e=>e.actor===p.id&&e.start<end-1e-6&&e.end>start+1e-6)){
      motionInfo.textContent='同角色已有片段。請將播放頭移到空位，或者縮短選段。';return;
    }
    const job=++jobId;
    let detector;
    video.pause();motionRun.disabled=$('motionFile').disabled=true;motionInfo.textContent='載入動捕模型…';
    try{
      const {FilesetResolver,PoseLandmarker}=await import('./pose/vision_bundle.mjs');
      const wasm=await FilesetResolver.forVisionTasks(new URL('./pose/wasm',import.meta.url).href);
      if(job!==jobId)return;
      detector=await PoseLandmarker.createFromOptions(wasm,{baseOptions:{modelAssetPath:new URL('./pose/pose.bin',import.meta.url).href,delegate:'CPU'},runningMode:'VIDEO',numPoses:1,minPoseDetectionConfidence:.45,minTrackingConfidence:.45});
      if(job!==jobId)return;
      const canvas=document.createElement('canvas'),ctx=canvas.getContext('2d',{alpha:false});
      const scale=Math.min(1,800/Math.max(video.videoWidth,video.videoHeight));
      canvas.width=Math.round(video.videoWidth*scale);canvas.height=Math.round(video.videoHeight*scale);
      const path=[],n=Math.ceil(len*(mobile?10:15)),indices=[0,11,12,13,14,15,16,23,24,25,26,27,28,7,8];
      let last,origin;
      for(let i=0;i<=n;i++){
        if(job!==jobId)return;
        const t=len*i/n;
        await readFrame(Math.min(from+t,video.duration-.005));if(job!==jobId)return;
        ctx.drawImage(video,0,0,canvas.width,canvas.height);
        const result=detector.detectForVideo(canvas,Math.round(t*1000)+1);
        const points=result.worldLandmarks?.[0],image=result.landmarks?.[0];
        if(points&&image&&[11,12,23,24].every(k=>points[k].visibility>.36)){
          const joints=indices.flatMap((k,j)=>{
            const x=points[k],weight=x.visibility<.38?.08:.58;
            return [x.x,-x.y,-x.z].map((v,a)=>Math.round(last?T.MathUtils.lerp(last[3*j+a],v*1000,weight):v*1000));
          });
          const center=(image[23].x+image[24].x)*.5;
          origin??=center;
          const offset=$('motionTravel').checked?T.MathUtils.clamp((center-origin)*canvas.width/canvas.height*2.2,-2,2):0;
          const angle=rad(base.r),x=base.x+offset*Math.cos(angle),y=base.y+offset*Math.sin(angle);
          const prev=path.at(-1)??base,ok=canWalk(x,-y);
          path.push({t:start+t,x:ok?x:prev.x,y:ok?y:prev.y,r:base.r,pose:0,stride:0,gait:0,joints});
          last=joints;
        }
        if(i%3===0){motionInfo.textContent='分析緊 '+Math.round(100*i/n)+'% · '+path.length+' 格';await new Promise(r=>setTimeout(r,0))}
      }
      if(job!==jobId)return;
      if(path.length<2||path.length<.25*n)throw Error('未能追蹤到足夠動作。請揀光線充足、單人全身入鏡嘅片段。');
      path[0].t=start;path.at(-1).t=end;
      const clip={id:rid(),actor:p.id,layer:p.id,start,end,path,capture:true};
      checkpoint();if(end>timeline())resizeTimeline(end,true);
      events.push(clip);arm(null);selectedEvent=clip;seekTo(start/timeline());refreshRail();
      captureBox.close();checkpoint();saveProject();notifyShot(p.name+' · 動捕 '+len.toFixed(2)+' 秒');
    }catch(e){
      if(job===jobId){motionInfo.textContent=e.message||'動捕失敗，請試另一段影片。';console.warn(e)}
    }finally{
      detector?.close();
      if(job===jobId)motionRun.disabled=$('motionFile').disabled=false;
    }
  };
  const filmPoses=new Map();
  $('filmActor').replaceChildren(...cast.map(p=>new Option(p.name,p.id)));
  $('filmPose').innerHTML=$('actPose').innerHTML;
  const filmActor=()=>cast.find(p=>p.id===$('filmActor').value);
  $('filmActor').onchange=()=>{
    const p=filmActor();delete $('filmPose').dataset.last;
    $('filmPose').value=filmPoses.get(p)??eventPose(events,p,positionTime()).pose;
  };
  $('filmPose').onchange=()=>{if(!actorLock&&rec&&!blocked($('filmActor').value)){filmPoses.set(filmActor(),+$('filmPose').value);dirty=true}};
  $('actPose').onchange=()=>{
    const take=movement||staged;
    if(take){
      if(take.value.seat&&+$('actPose').value===4){$('actPose').value=take.value.pose;return}
      delete take.value.joints;
      take.value.pose=+$('actPose').value;
      if(movement)movement.path.at(-1).pose=take.value.pose;
      dirty=true;
    }
  };
  let countdown=null;
  function cancelCount(){
    if(!countdown)return;
    clearInterval(countdown.timer);countdown=null;
    $('roleName').disabled=false;syncClipboard();
    studio.removeAttribute('data-count');$('countdown').hidden=true;
    monitor.toggleAttribute('data-follow',!!staged);
    $('roll').textContent=armed?'● 動作':'● 錄影';
    $('actRecord').textContent='● R 錄動作';dirty=true;
  }
  function cueTake(performer=null){
    wakeAir();camDrag=null;
    if(!performer)seekTo(inTime/timeline());
    const cue=countdown={performer,start:performer?positionTime():inTime,until:performance.now()+3000};
    $('roleName').disabled=true;syncClipboard();
    studio.setAttribute('data-count','');
    monitor.toggleAttribute('data-follow',!!performer);
    $('countdown').hidden=false;$('roll').textContent='取消倒數';
    $('actRecord').textContent='取消倒數';dirty=true;
    const tickCount=()=>{
      if(countdown!==cue)return;
      const left=Math.ceil((cue.until-performance.now())/1000);
      if(left>0){$('countdown').textContent=left;return}
      cancelCount();
      if(!studioOn||playing||reelBusy||document.hidden)return;
      if(performer)beginMotion(performer,cue.start);else runShot(true);
    };
    cue.timer=setInterval(tickCount,50);tickCount();
  }
  document.addEventListener('visibilitychange',()=>{if(document.hidden)cancelCount()});
  $('actRecord').onclick=requestRecord;
  function requestRecord(){
    if(countdown)return cancelCount();
    if(movement||rec){
      const at=movement?Math.min(movement.end,Math.max(movement.start+1/30,step*seconds))/timeline():playFraction();
      stopShot();seekTo(at);return;
    }
    if(playing||reelBusy)return;
    stopChase();if(!drawer.hidden)dock(false);
    const person=armed||(selectedEvent&&catalog[selectedEvent.actor]);
    if(person&&!takeGap(person,positionTime()))return notifyShot(person.name+' · 請揀至少一格嘅空位錄動作');
    if(!armed&&person)arm(person);
    if(!armed&&cameraBlocked())return notifyShot('請先解鎖或啟用鏡頭軌');
    if(!armed)return cueTake();
    if(!armed.rig){fetchActor(armed);notifyShot('載入 '+armed.name+' 中，請稍後再試');return}
    if(armed.seat){notifyShot('請先企返起身');return}
    cueTake(staged);
  }
  function beginMotion(performer,start){
    // Re-check at the end of the countdown, before taking ownership of the track.
    const gap=takeGap(performer.p,start);
    if(!gap||staged!==performer)return notifyShot('呢段時間未能錄製，請再揀空位');
    start=gap.start;
    if(events.some(e=>e.actor===performer.p.id&&Math.abs(e.end-start)<1e-7)){
      performer.value=eventPose(events,performer.p,start);
      performer.hold=true;
    }
    if(!performer.hold)delete performer.value.joints;
    movement={...performer,start,end:gap.end,path:[{...performer.value,t:start}]};
    staged=null;
    seek=movement.start/timeline();runShot(false);
    monitor.toggleAttribute('data-follow',true);
    $('actRecord').disabled=false;$('actPose').disabled=false;
    $('actRecord').textContent='■ R 停止';$('roll').textContent='■ 停止';
    paintEvents();
  }
  function advanceMotion(t){
    t=Math.min(t,movement.end);
    const {value:v,path}=movement;
    const dt=t-path.at(-1).t;
    if(dt<=0)return;
    if(movement.hold&&(keys.size||steering.lengthSq())){
      movement.hold=false;delete v.joints;
    }
    if(!movement.hold){camActStep(v,dt);stepPerformer(movement,dt)}
    path.push({...v,t});
    const bar=tracks.querySelector('.hot');
    if(bar)bar.style.width=100*(t-movement.start)/timeline()+'%';
  }
  function stepPerformer({value:v,p,view},dt){
    if(v.seat||v.bikeKind||v.ride){v.speed=0;return}
    locomotion(v,p,view.rotation.y,dt);
  }
  function finishMovement(){
    const {path,start,p}=movement;
    const end=step*seconds>=movement.end-1e-7?movement.end:Math.min(movement.end,Math.max(start+1/30,step*seconds));
    if(path.at(-1).t<end)advanceMotion(end);
    const e={id:rid(),layer:movement.layer,actor:p.id,start,end,path};
    const atCut=events.some(o=>o.actor===p.id&&Math.abs(o.start-end)<1e-7);
    const pose={value:atCut?eventPose(events,p,end):path.at(-1),hold:true,
      yaw:movement.view.rotation.y,pitch:movement.view.rotation.x,layer:movement.layer};
    events=withTake(e);
    monitor.removeAttribute('data-follow');
    movement=null;$('actRecord').textContent='● R 錄動作';
    arm(p,pose);
    if(!events.includes(e))return notifyShot('同原有片段重疊，已保留原有動作');
    selectedEvent=e;paintEvents();
    notifyShot(p.name+' · 已錄 '+(end-start).toFixed(2)+' 秒');
    queueMicrotask(()=>saveProject());
  }
  function withTake(e){
    // Autosave and final commit both append, never cut an existing clip.
    if(events.some(o=>o.actor===e.actor&&o.start<e.end&&o.end>e.start))return events;
    return [...events,e];
  }
  // RETIME BEGIN
  // Source seconds never change. Integrate a linear speed ramp in timeline time.
  const rateCurve=e=>e.curve||[e.start,e.end].map(s=>({s,l:1,r:1}));
  function rateNodes(e){
    let at=e.start;
    const curve=rateCurve(e);
    return curve.map(({s,l,r},i)=>{
      if(i)at+=2*(s-curve[i-1].s)/(curve[i-1].r+l);
      return {s,l,r,at};
    });
  }
  function sourceAt(e,t){
    if(!e.curve)return {s:Math.min(t,e.end),l:1,r:1};
    const points=rateNodes(e);
    for(let i=1;i<points.length;i++){
      const a=points[i-1],b=points[i];
      if(t>b.at)continue;
      const dt=Math.max(0,t-a.at),u=dt/(b.at-a.at);
      const v=a.r+(b.l-a.r)*u;
      return {s:a.s+dt*(a.r+v)*.5,l:v,r:v};
    }
    return points.at(-1);
  }
  function sliceEvent(e,start,end){
    const a=sourceAt(e,start),b=sourceAt(e,end);
    const curve=[a,...rateCurve(e).filter(k=>k.s>a.s+1e-8&&k.s<b.s-1e-8),b].map(({s,l,r})=>({s,l,r}));
    const first=e.path.findIndex(k=>k.t>=a.s),last=e.path.findIndex(k=>k.t>=b.s);
    return {...e,start,end,curve,path:e.path.slice(first<0?-1:Math.max(0,first-1),last<0?undefined:last+1)};
  }
  // Interval i joins curve[i] and curve[i+1]. Scaling only its two facing speeds
  // changes its duration and leaves every other interval untouched.
  function rateFit(curve,i,duration){
    const a=curve[i],b=curve[i+1],factor=2*(b.s-a.s)/(a.r+b.l)/duration;
    a.r*=factor;b.l*=factor;
    if(!i)a.l=a.r;
    if(i+2===curve.length)b.r=b.l;
    return curve;
  }
  function rateFlat(curve,duration){
    const v=(curve.at(-1).s-curve[0].s)/duration;
    for(const k of curve)k.l=k.r=v;
    return curve;
  }
  // Edge handle: with no speed points the whole clip takes one rate, otherwise only the end interval.
  function rateStretch(curve,left,duration){
    if(curve.length===2)return rateFlat(curve,duration);
    const nodes=rateNodes({start:0,curve}),i=left?0:curve.length-2;
    return rateFit(curve,i,nodes[i+1].at-nodes[i].at+duration-nodes.at(-1).at);
  }
  // Removing a point keeps the combined duration, so the clip and other points stay put.
  function rateDrop(curve,i){
    if(!Number.isInteger(i)||i<1||i>=curve.length-1)return false;
    const nodes=rateNodes({start:0,curve}),duration=nodes[i+1].at-nodes[i-1].at;
    curve.splice(i,1);
    if(curve.length===2)rateFlat(curve,duration);else rateFit(curve,i-1,duration);
    return true;
  }
  // Dragging a diamond keeps its source frame and both neighbouring boundaries.
  function rateShift(curve,i,offset){
    const nodes=rateNodes({start:0,curve});
    rateFit(curve,i-1,offset-nodes[i-1].at);
    return rateFit(curve,i,nodes[i+1].at-offset);
  }
  // RETIME END
  const rateBar=$('rateBar'),pct=$('ratePct');
  let rateOpen=false,ratePoint=null,segment=0;
  const percent=v=>+(100*v).toFixed(2);
  const averageRate=e=>(rateCurve(e).at(-1).s-rateCurve(e)[0].s)/(e.end-e.start);
  function paintRate(){
    const e=selectedEvent;
    rateBar.hidden=!e||playing;
    if(!e){rateOpen=false;ratePoint=null;$('rateMode').value='all';return}
    const node=rateNodes(e)[ratePoint];
    $('rateToggle').setAttribute('aria-expanded',String(rateOpen));
    $('rateToggle').textContent=(rateOpen?'變速 · ':'裁剪 · ')+percent(averageRate(e))+'% '+(rateOpen?'▴':'▾');
    $('rateEditor').hidden=!rateOpen;
    $('rateLength').textContent=(e.end-e.start).toFixed(2)+' s';
    $('rateMode').value=node?'point':$('rateMode').value==='point'?'all':$('rateMode').value;
    $('rateRemove').disabled=!node||!ratePoint||ratePoint===rateCurve(e).length-1;
    pct.value=percent(node?(node.s!==rateCurve(e).at(-1).s?node.r:node.l):averageRate(e));
  }
  function toggleRate(){
    if(playing||reelBusy)return;
    if(!selectedEvent){
      const t=positionTime(),here=events.filter(e=>!blocked(e.actor)&&e.start<=t&&t<=e.end);
      if(here.length===1)selectedEvent=here[0];
      else if(events.length===1&&!blocked(events[0].actor))selectedEvent=events[0];
      else return notifyShot('請先揀角色事件，再撳 T 變速');
    }
    rateOpen=!rateOpen;ratePoint=null;$('rateMode').value='all';paintEvents();
  }
  $('rateToggle').onclick=toggleRate;
  const scaleCurve=(e,f)=>rateCurve(e).map(({s,l,r})=>({s,l:l*f,r:r*f}));
  function rateLimit(e){
    return Math.min(timeline()+3600-motionTime(),...events.filter(o=>o!==e&&layerOf(o)===layerOf(e)&&o.start>=e.end-1e-7).map(o=>o.start));
  }
  function extendTimeline(end){
    const total=timeline();
    if(end<=total+1e-7)return;
    const old=motionTime();
    setTravel(frames.map(f=>f.u*old),old+end-total);
  }
  function applyCurve(curve,point=null){
    const e=selectedEvent;
    if(!e||blocked(e.actor)||actorLock||playing||reelBusy)return;
    const n=rateNodes({...e,curve}),end=n.at(-1).at;
    if(!Number.isFinite(end)||end-e.start<1/30-1e-7||end>rateLimit(e)+1e-7){
      notifyShot('長度超出可用範圍，請預留至少一格，避免撞到下一段動作');paintEvents();return;
    }
    const head=positionTime();
    checkpoint();
    e.curve=curve;e.end=end;ratePoint=point;
    extendTimeline(end);
    seek=(n[point]?.at??head)/timeline();
    refreshRail();dirty=true;saveProject();checkpoint();
  }
  function insertRate(e,curve,t){
    const k=sourceAt(e,t);
    const match=curve.findIndex(o=>Math.abs(o.s-k.s)<1e-7);
    if(match>=0)return match;
    const i=curve.findIndex(o=>o.s>k.s);
    curve.splice(i,0,k);return i;
  }
  function pointAtHead(){
    const e=selectedEvent,t=positionTime();
    if(!e||t<e.start-.0001||t>e.end+.0001){notifyShot('將播放頭移到所選事件內');paintRate();return}
    if(t-e.start<.5/30||e.end-t<.5/30){
      ratePoint=null;paintEvents();notifyShot('片段頭尾唔使加速度幀，請移入片段中間');return;
    }
    const near=rateNodes(e).findIndex(k=>Math.abs(k.at-t)<.5/30);
    if(near>0){ratePoint=near;paintEvents();return}
    const curve=scaleCurve(e,1);
    const i=insertRate(e,curve,t);
    applyCurve(curve,i);
  }
  function removeRatePoint(i=ratePoint){
    if(!selectedEvent||playing)return;
    const curve=scaleCurve(selectedEvent,1);
    if(!rateDrop(curve,i))return notifyShot('先揀一個速度菱形。要刪除整段，請撳 ⌘R 返裁剪模式');
    applyCurve(curve);
  }
  function toggleRateKey(){
    const t=positionTime();
    if(!selectedEvent){
      const here=events.filter(e=>!blocked(e.actor)&&t>=e.start-1e-7&&t<=e.end+1e-7);
      if(here.length!==1)return notifyShot('先揀一段角色事件');
      selectedEvent=here[0];
    }
    const e=selectedEvent;
    if(t<e.start-1e-7||t>e.end+1e-7)return notifyShot('將播放頭移到所選事件內');
    rateOpen=true;
    const nodes=rateNodes(e),i=nodes.findIndex((k,j)=>j>0&&j<nodes.length-1&&Math.abs(k.at-t)<.5/30);
    if(i>=1)return removeRatePoint(i);
    pointAtHead();
  }
  $('rateAdd').onclick=pointAtHead;
  $('rateRemove').onclick=()=>removeRatePoint();
  $('rateReset').onclick=()=>{ $('rateMode').value='all';applyCurve([rateCurve(selectedEvent)[0],rateCurve(selectedEvent).at(-1)].map(({s})=>({s,l:1,r:1}))) };
  $('rateMode').onchange=()=>{
    if($('rateMode').value==='segment')segment=Math.max(0,rateNodes(selectedEvent).findLastIndex(k=>k.at<=positionTime()));
    if($('rateMode').value==='point')return pointAtHead();
    ratePoint=null;paintEvents();
    if($('rateMode').value==='range')pct.value=percent(sourceAt(selectedEvent,Math.max(selectedEvent.start,inTime)).r);
  };
  function setPercent(){
    const e=selectedEvent,v=+pct.value/100,mode=$('rateMode').value;
    if(!e||playing||!(v>0)){paintRate();return}
    if(mode==='segment'){
      const curve=scaleCurve(e,1);segment=Math.min(segment,curve.length-2);
      curve[segment].r=curve[segment+1].l=v;
      return applyCurve(curve);
    }
    if(mode==='all')return applyCurve(scaleCurve(e,v/averageRate(e)));
    const curve=scaleCurve(e,1);
    if(mode==='point'&&curve[ratePoint]){
      curve[ratePoint].l=curve[ratePoint].r=v;applyCurve(curve,ratePoint);
    }else if(mode==='range'){
      const a=Math.max(e.start,inTime),b=Math.min(e.end,outTime??timeline());
      if(b-a<1/30-1e-7)return notifyShot('IN／OUT 要覆蓋所選事件至少一格');
      const i=insertRate(e,curve,a),j=insertRate(e,curve,b);
      curve[i].r=curve[j].l=v;curve.splice(i+1,j-i-1);
      $('rateMode').value='all';applyCurve(curve);
    }
  }
  $('rateApply').onclick=setPercent;
  pct.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();pct.blur();setPercent()}};
  function trimToHead(left){
    const e=chosenLight||selectedEvent;
    if(!e)return notifyShot('先揀一段角色或燈光事件');
    if(blocked(e.actor||'lights')||e.actor&&actorLock)return notifyShot('請先解鎖並啟用圖層');
    const at=Math.round(positionTime()*30)/30;
    if(at<e.start-1e-7||at>e.end+1e-7)return notifyShot('將播放頭移到所選片段入面');
    const start=left?at:e.start,end=left?e.end:at;
    if(end-start<1/30-1e-7)return notifyShot('片段要保留至少一格');
    if(Math.abs((left?e.start:e.end)-at)<1e-7)return;
    checkpoint();
    if(e.actor){
      e.trimSource??=scaleCurve(e,1);
      e.curve=sliceEvent(e,start,end).curve;
      ratePoint=null;
    }
    e.start=start;e.end=end;
    refreshRail();seekTo(at/timeline());saveProject();checkpoint();dirty=true;
  }
  function rateHandles(row,clip,e,total){
    for(const left of [true,false]){
      const handle=document.createElement('button');
      handle.className='rateEdge'+(rateOpen?' speedEdge':' trimEdge');
      handle.textContent=rateOpen?'↔':left?'[':']';
      handle.title=rateOpen?'拉長減速 · 縮短加速':left?'⌘[ 裁片頭到播放頭':'⌘] 裁片尾到播放頭';
      handle.setAttribute('aria-label',(left?'起點':'終點')+' · '+handle.title);
      handle.style.left=100*(left?e.start:e.end)/total+'%';row.append(handle);
      handle.onpointerdown=ev=>{
        if(playing||reelBusy||ev.button!==0||countdown||actorLock||blocked(e.actor))return;
        ev.preventDefault();handle.setPointerCapture(ev.pointerId);
        const x=ev.clientX,len=e.end-e.start,unit=total/row.getBoundingClientRect().width;
        const prev=Math.max(0,...events.filter(o=>o!==e&&layerOf(o)===layerOf(e)&&o.end<=e.start).map(o=>o.end));
        const speed=rateOpen;
        const base=e.trimSource||scaleCurve(e,1);
        const low=speed?prev:Math.max(prev,e.start-(rateCurve(e)[0].s-base[0].s)/rateCurve(e)[0].l);
        // Stretching may lengthen the timeline; trimming only reveals recorded source.
        const high=speed?rateLimit(e):Math.min(total,rateLimit(e),e.end+(base.at(-1).s-rateCurve(e).at(-1).s)/rateCurve(e).at(-1).r);
        const marks=rateNodes(e),span=left?[0,1]:[marks.length-2,marks.length-1];
        const first=speed?marks[1].at:e.end,last=speed?marks.at(-2).at:e.start;
        let a=e.start,b=e.end;
        handle.onpointermove=m=>{
          if(!handle.hasPointerCapture(m.pointerId))return;
          const raw=(left?e.start:e.end)+(m.clientX-x)*unit;
          const at=magnet(raw,unit,[e],[0],positionTime(),Math.round(raw*30)/30);
          if(left)a=T.MathUtils.clamp(at,low,first-1/30);
          else b=T.MathUtils.clamp(at,last+1/30,high);
          handle.style.left=100*(left?a:b)/total+'%';
          clip.style.left=100*a/total+'%';clip.style.width=100*(b-a)/total+'%';
          const [p,q]=span.map(i=>marks[i]),changed=q.at-p.at+(b-a-len);
          $('rateLength').textContent=(b-a).toFixed(2)+' s · '+(speed?(marks.length>2?(left?'首段 ':'尾段 '):'')+percent((q.s-p.s)/changed)+'%':'裁剪');
        };
        handle.onpointerup=m=>{
          if(!handle.hasPointerCapture(m.pointerId)||Math.abs(b-a-len)<1e-7)return;
          let curve;
          checkpoint();
          if(speed)curve=rateStretch(scaleCurve(e,1),left,b-a);
          else {
            if(!e.trimSource)e.trimSource=base;
            // Keep the samples and speed nodes outside the current edit, for roll-back.
            curve=scaleCurve(e,1);
            if(a<e.start||b>e.end){
              const before=base.filter(k=>k.s<curve[0].s-1e-7),after=base.filter(k=>k.s>curve.at(-1).s+1e-7);
              const full=[...before,...curve,...after];
              const at=rateNodes({start:0,curve:full})[before.length].at;
              const source={...e,curve:full,start:e.start-at,end:Infinity};
              curve=sliceEvent(source,a,b).curve;
            }else curve=sliceEvent(e,a,b).curve;
          }
          Object.assign(e,{start:a,end:b,curve});ratePoint=null;
          extendTimeline(b);
          refreshRail();seekTo((left?a:b)/timeline());saveProject();checkpoint();dirty=true;
        };
        handle.onpointercancel=()=>paintEvents();
      };
    }
    if(!rateOpen)return;
    const lane=document.createElement('div');lane.className='evRow rateLane';
    lane.innerHTML='<span>速度</span>';tracks.append(lane);
    const nodes=rateNodes(e);
    segment=Math.min(segment,nodes.length-2);
    for(let i=0;i<nodes.length-1;i++){
      const a=nodes[i],b=nodes[i+1],button=document.createElement('button');
      button.className='speedPart';button.style.left=100*a.at/total+'%';button.style.width=100*(b.at-a.at)/total+'%';
      button.textContent=percent((b.s-a.s)/(b.at-a.at))+'%';
      button.title=a.at.toFixed(2)+' – '+b.at.toFixed(2)+' s · 只改呢段';
      const active=$('rateMode').value==='segment'&&segment===i;
      button.setAttribute('aria-pressed',String(active));
      if(active)pct.value=percent((b.s-a.s)/(b.at-a.at));
      button.onclick=()=>{ratePoint=null;segment=i;$('rateMode').value='segment';paintEvents();pct.focus();pct.select()};
      lane.append(button);
    }

    for(let i=1;i<nodes.length-1;i++){
      const k=nodes[i],dot=document.createElement('button');dot.className='rateDot';dot.textContent='◆';
      dot.style.left=100*k.at/total+'%';dot.setAttribute('aria-pressed',String(i===ratePoint));
      dot.title=k.at.toFixed(2)+' s · '+(k.l!==k.r?percent(k.l)+'% → ':'')+percent(k.r)+'% · Delete 移除';
      dot.onclick=()=>{if(!playing){ratePoint=i;seekTo(k.at/timeline());paintEvents()}};
      {
        dot.onpointerdown=ev=>{
          if(playing||reelBusy||ev.button!==0||actorLock||blocked(e.actor))return;
          dot.setPointerCapture(ev.pointerId);
          const prev=nodes[i-1],next=nodes[i+1],unit=total/lane.getBoundingClientRect().width;
          let dest=k.at;
          dot.onpointermove=m=>{
            if(!dot.hasPointerCapture(m.pointerId)||Math.abs(m.clientX-ev.clientX)<3)return;
            const room=Math.min(1/30,(next.at-prev.at)/2);
            dest=T.MathUtils.clamp(k.at+unit*(m.clientX-ev.clientX),prev.at+room,next.at-room);
            dot.style.left=100*dest/total+'%';
          };
          dot.onpointerup=m=>{
            if(dest===k.at||!dot.hasPointerCapture(m.pointerId))return;
            applyCurve(rateShift(scaleCurve(e,1),i,dest-e.start),i);
          };
          dot.onpointercancel=()=>paintEvents();
        };
      }
      lane.append(dot);
    }
  }
  function bindEventDrag(clip,row,e,total){
    clip.onpointerdown=ev=>{
      if(row===compact){
        ev.stopPropagation();
        e=events.find(c=>c.id===e.id);
      }
      if(!e||playing||reelBusy||ev.button!==0||movement||countdown||actorLock||blocked(e.actor))return;
      const head=positionTime();
      const x=ev.clientX,unit=total/row.getBoundingClientRect().width,len=e.end-e.start;
      let moved=false,dest=e.start;
      clip.setPointerCapture(ev.pointerId);
      clip.onpointermove=m=>{
        if(!clip.hasPointerCapture(m.pointerId)||!moved&&Math.abs(m.clientX-x)<4)return;
        if(!moved)checkpoint();
        moved=true;
        const raw=e.start+(m.clientX-x)*unit;
        const wanted=magnet(raw,unit,[e],[0,len],head,Math.round(raw*30)/30);
        let first=0,best=Infinity;
        for(const next of [...events.filter(o=>o!==e&&layerOf(o)===layerOf(e)).sort((a,b)=>a.start-b.start),{start:total}]){
          if(next.start-first>=len-1e-7){
            const at=T.MathUtils.clamp(wanted,first,next.start-len);
            if(Math.abs(at-wanted)<best){best=Math.abs(at-wanted);dest=at}
          }
          first=next.end;
        }
        const offset=(dest-e.start)/unit;
        clip.style.transform='translate('+offset+'px,'+(row===compact?'-50%':'0')+')';
        if(e===selectedEvent){
          for(const grip of row.querySelectorAll('.rateEdge'))grip.style.transform='translateX(calc(-50% + '+offset+'px))';
          if(rateOpen)for(const dot of tracks.querySelectorAll('.rateDot'))dot.style.marginLeft=offset+'px';
        }
        $('timecode').textContent=dest.toFixed(2)+' – '+(dest+len).toFixed(2)+' s';
      };
      clip.onpointerup=m=>{
        if(!clip.hasPointerCapture(m.pointerId))return;
        clip.style.transform='';
        if(!moved){
          if(row===compact){
            const p=catalog[e.actor];if(!p.rig)fetchActor(p);
            seekTo(e.start/total);arm(p);eventControls.show();updateCameraUI();
          }
          return;
        }
        // Preserve original sample times. Only the clip's timeline origin moves.
        e.curve=scaleCurve(e,1);e.start=dest;e.end=dest+len;
        if(staged&&row!==compact)arm(null);
        if(staged)staged.at=-1;
        selectedEvent=e;ratePoint=null;seekTo(dest/total);paintEvents();saveProject();checkpoint();dirty=true;
      };
      clip.onpointercancel=()=>{clip.style.transform="";if(moved){paintEvents();seekTo(positionTime()/total)}};
    };
  }
  function overlapsClip(actor,start,end,except=null){
    return (actor?events:lightClips).some(c=>c!==except&&(!actor||c.actor===actor)&&
      c.start<end-1e-7&&c.end>start+1e-7);
  }
  function pasteClip(source){
    // A selected rehearsal track is an explicit destination. Otherwise paste in place on the source track.
    const actor=source.actor?(staged?.p.id??source.actor):null;
    if(blocked(actor||'lights')||actor&&actorLock)return;
    const total=timeline(),start=positionTime(),end=start+(source.end-source.start);
    if(overlapsClip(actor,start,end))return notifyShot('呢段時間已有片段，請揀另一個空位');
    const travel=motionTime();
    if(travel+end-total>3600+1e-7)return notifyShot('超過時間軸上限，請將播放頭移前');
    checkpoint();
    const clip=cloneClip(source);
    if(actor){
      // Sample timestamps are in source time, including handles outside a trim.
      clip.curve=scaleCurve(clip,1);clip.actor=clip.layer=actor;
    }
    Object.assign(clip,{id:rid(),start,end});
    arm(null);groupReset();ratePoint=null;rateOpen=false;
    if(end>total)setTravel(frames.map(f=>f.u*travel),travel+end-total);
    if(actor){
      events.push(clip);selectedEvent=clip;
      if(!catalog[actor].rig)fetchActor(catalog[actor]);
    }else{
      lightClips.push(clip);lightClips.sort((a,b)=>a.start-b.start);selectLight(clip);
    }
    seekTo(start/timeline());refreshRail();saveProject();checkpoint();
    notifyShot('已貼上 '+(actor?catalog[actor].name+' 嘅動作':'燈光效果')+(end>total+1e-7?' · 已延長時間軸':''));
  }
  $('clipActor').onchange=changeClipActor;
  function changeClipActor(ev){
    const clip=selectedEvent,id=ev.target.value;
    ev.target.blur();
    if(!clip||id===clip.actor)return;
    ev.target.value=clip.actor;
    if(actorLock||blocked(clip.actor)||blocked(id)||playing||countdown||reelBusy||catalog[id].seat)return;
    if(overlapsClip(id,clip.start,clip.end))return notifyShot(catalog[id].name+' 呢段時間已有動作');
    checkpoint();
    if(staged)arm(null);
    clip.actor=clip.layer=id;selectedEvent=clip;
    if(!catalog[id].rig)fetchActor(catalog[id]);
    releaseFrame();refreshRail();dirty=true;saveProject();checkpoint();
    notifyShot('已將呢段動作轉畀 '+catalog[id].name);
  };
  function deleteClip(clip){
    if(actorLock||blocked(clip.actor)||playing||countdown||reelBusy||!events.includes(clip))return;
    checkpoint();events=events.filter(e=>e!==clip);
    selectedEvent=null;ratePoint=null;rateOpen=false;
    if(staged?.layer===layerOf(clip))arm(null);
    refreshRail();dirty=true;saveProject();checkpoint();
  }
  function paintEvents(){
    syncPeople(trackFlags,visibilityBusy());
    drawLights();
    const scroll=tracks.scrollTop;paintRate();syncClipboard();
    $('roleName').disabled=playing||!!countdown||reelBusy;
    $('clipActor').hidden=!!staged;
    $('roleName').title=selectedEvent?'只更改所選片段嘅角色':'切換試位角色';
    if(selectedEvent)$('clipActor').value=selectedEvent.actor;
    tracks.replaceChildren();
    const total=timeline();
    const layers=new Map();
    trackControls($('trimRow'),'camera','鏡頭');
    studio.toggleAttribute('data-camera-locked',cameraBlocked());
    studio.toggleAttribute('data-camera-off',!!trackFlags.camera?.off);
    for(const id of ['camReset','rig','lens','panAngle','tiltAngle','alt','focusCam','useTake'])if($(id))$(id).inert=cameraBlocked();
    rig.inert=cameraBlocked();
    for(const input of inputs)input.inert=cameraBlocked();
    $('newFx').inert=blocked('lights');
    for(const [i,person] of cast.entries()){
      if(rolePick.children[i+1])rolePick.children[i+1].disabled=blocked(person.id);
      $('roleName').options[i].disabled=blocked(person.id)||!!person.seat;
      $('clipActor').options[i].disabled=blocked(person.id)||!!person.seat;
    }
    for(const e of events){
      const id=layerOf(e);
      if(!layers.has(id))layers.set(id,{p:catalog[e.actor],list:[]});
      layers.get(id).list.push(e);
    }
    for(const p of cast)if(!layers.has(p.id)&&(trackFlags[p.id]?.locked||parkedStage?.id===p.id||staticRoles[p.id]))layers.set(p.id,{p,list:[]});
    const active=movement||staged;
    const target=active?.layer??(selectedEvent&&layerOf(selectedEvent));
    if(active&&!layers.has(target))layers.set(target,{p:active.p,list:[]});
    if(!rolePick.hidden)layers.set('new',{list:[]});
    $('cameraTrack').setAttribute('aria-pressed',String(!target&&rolePick.hidden));
    if(!playing&&!countdown)$('roll').textContent=target?'● 動作':'● 錄影';
    for(const [id,{p,list}] of layers){
      const row=document.createElement('div');row.className='evRow';
      tracks.append(row);row.dataset.layer=id;
      if(!p){row.classList.add('newLayer');row.textContent='新事件 · 揀角色';continue}
      const title=document.createElement('button');title.className='trackTarget';
      title.textContent=p.name;title.title='揀 '+p.name+' · 第三身試位及錄製';
      title.setAttribute('aria-pressed',String(target===id));
      title.onclick=()=>{
        if(playing||countdown||reelBusy)return;
        arm(p,null,id);
      };
      row.append(title);trackControls(row,id,p.name);title.inert=blocked(id);
      if(!blocked(id)){
        row.title='點空位揀 '+p.name+' 同移動播放頭 · R 錄至下一段';
        row.style.cursor='crosshair';
        row.onclick=ev=>{
          if(ev.target!==row||playing||countdown||reelBusy||actorLock||blocked(id))return;
          const rect=row.getBoundingClientRect();
          const t=magnet(T.MathUtils.clamp((ev.clientX-rect.left)/rect.width,0,1)*total,total/rect.width);
          const gap=takeGap(p,t);
          if(!gap)return notifyShot('請揀至少一格嘅空位');
          seekTo(gap.start/total);
          if(!p.rig)fetchActor(p);
          arm(p);
          notifyShot(p.name+' · '+gap.start.toFixed(2)+' – '+gap.end.toFixed(2)+' s · R 錄動作');
        };
      }
      if(movement?.layer===id)list.push(movement);
      if(!list.length){row.classList.add('newLayer');row.append(blocked(id)?'已暫停編輯':'試位 · R 錄動作')}
      list.sort((a,b)=>a.start-b.start);
      for(const e of list){
        const clip=document.createElement('button');clip.className='evClip';
        clip.style.left=100*e.start/total+'%';clip.style.width=100*(e===movement?0:e.end-e.start)/total+'%';
        clip.textContent=p.name+(e.capture?' · 動捕 ':' · ')+(e.end-e.start).toFixed(2)+'s';
        clip.title=p.name+'　'+e.start.toFixed(2)+' – '+e.end.toFixed(2)+'s · ⌘[ / ⌘] 裁到播放頭';
        clip.setAttribute('aria-pressed',String(e===selectedEvent));
        if(e===movement)clip.classList.add('hot');
        clip.onclick=()=>{
          if(playing)return;
          ratePoint=null;$('rateMode').value='all';
          if(chosenLight)closeLights();const same=e===selectedEvent;if(staged)arm(null);
          groupReset();selectedEvent=same?null:e;seekTo(e.start/timeline());paintEvents()
        };
        clip.inert=blocked(id);
        if(e!==movement&&!blocked(id))bindEventDrag(clip,row,e,total);
        row.append(clip);
        if(!playing&&!countdown&&!blocked(id)){
          const x=document.createElement('button');
          x.className='removeLayer';x.textContent='×';x.title='刪除 '+clip.title+' 呢段動作';
          x.setAttribute('aria-label',x.title);
          x.style.left='clamp(0px, calc('+100*e.start/total+'% + 6px), calc(100% - 18px))';
          x.onclick=()=>deleteClip(e);
          row.append(x);
        }

        if(e===selectedEvent&&!playing)rateHandles(row,clip,e,total);
      }
    }
    tracks.scrollTop=scroll;
    const chosen=[...tracks.children].find(r=>r.dataset.layer===target);
    if(chosen){
      const r=chosen.getBoundingClientRect(),b=tracks.getBoundingClientRect();
      if(r.top<b.top)tracks.scrollTop+=r.top-b.top;
      else if(r.bottom>b.bottom)tracks.scrollTop+=r.bottom-b.bottom;
    }
  }
  $('setIn').onclick=()=>mark('a',positionTime());
  $('setOut').onclick=()=>mark('b',positionTime());
  $('allTime').onclick=()=>$('clearRange').click();
  for(const [id,side] of [['inGrip','a'],['outGrip','b']]){
    const grip=$(id);
    grip.onpointerdown=e=>{if(!playing){e.preventDefault();grip.setPointerCapture(e.pointerId)}};
    grip.onpointermove=e=>{
      if(!grip.hasPointerCapture(e.pointerId)||playing)return;
      const rect=$('trimLine').getBoundingClientRect(),total=timeline();
      mark(side,Math.round((e.clientX-rect.x)*total*30/rect.width)/30);
      seekTo((side==='a'?inTime:outTime)/total);
    };
  }
  const home=$('reelHome'),retention=30*86400000;
  let fromLibrary=false,homePage='menu',createFrom='menu',purgeTimer;
  // A fresh camera session is temporary until it is edited or explicitly saved.
  let scratch=null,initialStamp='';
  function keepDraft(){
    if(!scratch)return;
    reels.unshift(scratch);scratch=null;initialStamp='';
  }
  const readyReel=(async()=>{
    try{
      const old=await storeFile('get','projects');
      reels=old?.reels||[];trash=old?.trash||[];
      // Read the library only. Selecting a board is always a user action.
      await expireReels();
    }catch{}
  })();
  // Write both lists and dispose of expired media in one transaction.
  async function persist(purge=[]){
    if(scratch&&(scratch.takes?.length||scratch.shots.length))keepDraft();
    saveBadge('儲存中');
    try{
      const db=await dbReady;
      await new Promise((resolve,reject)=>{
        const tx=db.transaction('files','readwrite'),store=tx.objectStore('files');
        tx.oncomplete=resolve;tx.onabort=tx.onerror=reject;
        store.put({reels,trash},'projects');
        for(const r of purge)for(const s of [...r.shots,...r.takes||[],...r.saved?.shots||[],...r.saved?.takes||[]])store.delete(s.id);
      });
      saveBadge('已存本機');return true;
    }catch{saveBadge('只限本次分頁');return false}
  }
  async function expireReels(){
    clearTimeout(purgeTimer);
    const now=Date.now(),expired=trash.filter(r=>r.trashedAt+retention<=now);
    trash=trash.filter(r=>r.trashedAt+retention>now);
    if(trash.length){
      const next=Math.min(...trash.map(r=>r.trashedAt+retention));
      purgeTimer=setTimeout(async()=>{
        await expireReels();
        if(home.open&&homePage==='bin')showReels('bin');
      },Math.min(2147483000,Math.max(100,next-now)));
    }
    if(expired.length){
      for(const r of expired)for(const s of r.shots)clipStore.delete(s.id);
      await persist(expired);
    }
  }
  function saveBadge(label){
    $('reelSaved').textContent=label;
    $('liveBadge').textContent=label;
    $('liveBadge').classList.toggle('warn',label==='只限本次分頁');
  }
  let lastDraft='',savingDraft=false;
  function draftStamp(){
    // Paths and speed edits are saved on commit. Avoid serialising long takes while idle.
    return JSON.stringify([project.id,project.name,filmAspect,shutterSpeed,shotMove,frames,focusKeys,frames.length?null:draftCamera,activeKey,seek,
      motionTime(),rig.value,inTime,outTime,editingShot,$('shotName').value,handheld.length,
      encodeLayout(),lighting,lightClips,trackFlags,festive,festiveLit,seasonTree,airWanted,staticRoles,stageSnapshot(),movement?.path.length,takeMotion?.path.length]);
  }
  setInterval(async()=>{
    if(!studioOn||!project||reelBusy||savingDraft||document.hidden||playing&&!movement&&!rec&&!live)return;
    if(lastDraft===draftStamp())return;
    savingDraft=true;
    try{await saveProject()}finally{savingDraft=false}
  },500);
  // Store complete coordinates independently of layout defaults and compact share links.
  // Keep the original IndexedDB key and the legacy layout for pre-snapshot projects.
  const sceneVersion=1;
  function sceneState(){
    const actors=cast.map(p=>({
      id:p.id,x:p.x,y:p.y,r:p.r,pose:p.pose,lastPose:p.lastPose,ride:p.ride,
      seat:p.seat??null,seatX:p.seatX,drive:p.drive||0,sit:p.sit||0,carry:!!p.carry,sip:p.sip||0,
      returnPoint:p.returnPoint?.toArray(),returnQ:p.returnQ?.toArray()
    }));
    return {version:sceneVersion,bikes:bikePlacement(),actors,treeLit:tree.lit,props:items.filter(p=>!p.actor).map(({id,x,y,r})=>({id,x,y,r})),
      holder:holder===visitor?'visitor':holder?.id,placed:placed?.toArray()};
  }
  function restoreScene(state){
    if(!state?.actors)return;
    enableTree(state.props?.some(p=>p.id==='tree')??tree.enabled);tree.lit=!!state.treeLit;
    for(const {id,x,y,r} of state.props||[]){
      const p=catalog[id];if(p&&!p.actor)Object.assign(p,{x,y,r});
    }
    restoreBikes(state.bikes);
    for(const p of cast){letGo(p);delete p.ride}
    for(const {id,returnPoint,returnQ,...value} of state.actors){
      const p=catalog[id];if(!p?.actor)continue;
      Object.assign(p,value);
      p.returnPoint=returnPoint?new T.Vector3().fromArray(returnPoint):null;
      p.returnQ=returnQ?new T.Quaternion().fromArray(returnQ):null;
    }
    holder=state.holder==='visitor'?visitor:catalog[state.holder]||null;
    visitor.carry=holder===visitor;
    placed=state.placed?new T.Vector3().fromArray(state.placed):null;
    syncTree();applyLayout(true);dirty=true;
  }
  // Keep the evaluated frame as well as the editable paths. Loading a saved frame
  // should not advance a half-completed action or add a camera key.
  let recalledFrame=null;
  function captureFrame(){
    if(recalledFrame)return recalledFrame;
    const t=countdown?.start??positionTime(),performer=movement||(!playing&&staged)||staticRole(events,parkedStage);
    const actors=cast.map(p=>{
      const base={ride:p.ride,x:p.x,y:p.y,r:p.r,pose:p.pose,seat:p.seat,drive:p.drive||0,sit:p.sit,carry:p.carry,sip:p.sip,stride:0,gait:0};
      const value=trackFlags[p.id]?.off?base:performer?.p===p?performer.value:
        events.some(e=>e.actor===p.id)?eventPose(events,p,t):staticRoles[p.id]?.value||base;
      return {id:p.id,value:{...value,pose:rec&&filmPoses.has(p)?filmPoses.get(p):value.pose}};
    });
    const lens=copyPose(sample(t/timeline()));
    if(takeMotion||live){
      lens.eye.copy(cineCam.position);lens.aim.copy(filmTarget);
      lens.mm=10.125/Math.tan(T.MathUtils.degToRad(cineCam.fov/2));
      lens.aperture=cineCam.userData.aperture;lens.focus=cineCam.userData.focus;
      lens.manual=true;lens.yaw=-T.MathUtils.radToDeg(cineCam.rotation.y);
      lens.pitch=T.MathUtils.radToDeg(cineCam.rotation.x);lens.bank=-T.MathUtils.radToDeg(cineCam.rotation.z);
    }
    return {bikes:Object.fromEntries([...roadBikes].map(([k,b])=>[k,b.display])),t,actors,lens,office:chairState(visibleChair)};
  }
  function releaseFrame(){if(recalledFrame){recalledFrame=null;dirty=true}}
  for(const type of ['pointerdown','keydown','wheel','input'])window.addEventListener(type,e=>{
    if(!studioOn||!recalledFrame||home.open||e.target?.closest?.('#newProject,#saveProject,#loadProject,#peopleButton,#peoplePanel,[data-switch=off]'))return;
    if(e.type==='keydown'&&(e.metaKey||e.ctrlKey||['Meta','Control','Shift','Alt'].includes(e.key)))return;
    releaseFrame();
  },true);
  function snapshotCamera(historyOnly=false){
    const pose=f=>({...copyPose(f),at:f.at,u:f.u});
    timeline();
    let clips=events;
    if(movement&&movement.path.at(-1).t>movement.start){
      clips=withTake({id:rid(),layer:movement.layer,actor:movement.p.id,start:movement.start,end:movement.path.at(-1).t,path:movement.path});
    }
    const captured=takeMotion?.changed&&takeMotion.path.length>1?takeMotion.path:handheld;
    const travel=Math.max(1,captured.at(-1)?.at||0);
    // Completed paths are immutable. A clip edit replaces its curve or slices a new path.
    return {motion:shotMove,aspect:filmAspect,shutter:shutterSpeed,sceneState:sceneState(),focusKeys:focusKeys.map(k=>({...k})),trackFlags,actorLock,parkedStage,staticRoles,lightClips:cloneLights(lightClips),events:historyOnly?clips.map(e=>({...e})):copyEvents(clips),stage:stageSnapshot(),
      keys:frames.map(pose),draft:frames.length?null:pose(draftCamera),
      activeKey,seek:playing?playFraction():seek,travel:motionTime(),rig:rig.value,
      handheld:captured.map(f=>({...pose(f),u:f.at/travel})),inTime,outTime,editingShot,shotName:$('shotName').value,
      layout:encodeLayout(),lights:{...lighting},festive,festiveLit,seasonTree,sound:airWanted
    };
  }
  function rememberCamera(){
    if(project===scratch&&initialStamp&&draftStamp()!==initialStamp)keepDraft();
    project.camera=snapshotCamera();
    if(recalledFrame)project.camera.instant=recalledFrame;
    project.savedAt=Date.now();lastDraft=draftStamp();
  }
  async function saveProject(manual=false){
    if(!studioOn||!project||reelBusy)return;
    if(manual||project.shots.length||project.takes?.length)keepDraft();
    rememberCamera();
    if(project===scratch){saveBadge('未開始編輯');return}
    if(manual){
      // This copy must be detached before the first await. Autosave updates only the draft.
      const cameraState=project.camera;
      cameraState.instant=captureFrame();
      cameraState.selection={keys:frames.flatMap((f,i)=>keyGroup.has(f)?[i]:[]),event:selectedEvent?.id,rateOpen,ratePoint};
      if(playing&&!movement)cameraState.stage=null;
      if(movement){
        const {p,layer,value,view}=movement;
        cameraState.stage={id:p.id,layer,value:{...value},yaw:view.rotation.y,pitch:view.rotation.x};
      }
      const {id,name,shots,takes,camera,savedAt}=project;
      project.saved=structuredClone({version:sceneVersion,id,name,shots,takes,camera,savedAt});
    }
    const saved=await persist();
    if(!saved)notifyShot('未能儲存到本機 · 暫時只限本分頁');
    else if(manual)notifyShot('已儲存「'+project.name+'」連同機位及角色動作');
  }
  $('saveProject').onclick=()=>saveProject(true);
  $('loadProject').title='載入分鏡板 · ⌘⌥S / ⌘L';
  $('loadProject').setAttribute('aria-keyshortcuts','Meta+Alt+S Meta+L Control+Alt+S Control+L');
  function projectDialog(page){
    if(!studioOn||home.open)return;
    if(playing||reelBusy||rec||countdown||movement||takeMotion)return notifyShot('請先停止錄影或預覽');
    keys.clear();releaseStick();
    saveProject();
    fromLibrary=false;showReels(page,'toolbar');home.showModal();
    if(page==='create')$('rhName').select();
  }
  $('newProject').onclick=()=>projectDialog('create');
  $('loadProject').onclick=()=>projectDialog('load');
  $('reelName').oninput=e=>{if(e.target.value.trim())project.name=e.target.value.trim()};
  document.addEventListener('visibilitychange',()=>{
    if(document.hidden)saveProject();
    else if(home.open&&homePage==='bin')expireReels().then(()=>showReels('bin'));
  });
  window.addEventListener('pagehide',()=>saveProject());
  function enterReel(r,library=false,quick=false){
    if(reelBusy||rec||!r)return;
    if(playing)stopShot();
    if(studioOn&&project!==r){checkpoint();rememberCamera()}
    releaseFrame();
    positionActors([],0);
    if(r!==scratch){scratch=null;initialStamp=''}
    project=r;
    const c=r.camera;
    if(!restoring)setFlight(true);
    shotMove=shotMotion(c?c.motion:sessionOptics?.motion);
    shutterSpeed=c?(c.shutter||60):(sessionOptics?.shutter||shutterSpeed);
    setFrameFormat(c?c.aspect:sessionOptics?.aspect??(studioOn?filmAspect:camera.aspect<.95?'9:16':'16:9'));
    trackFlags=c?.trackFlags||{};setActorLock(!!c?.actorLock);loadRoles(c);closeLights();lightClips=cloneLights(c?.lightClips);events=copyEvents(c?.events);arm(null);
    libraryMode=library;loadedSource=null;
    groupReset();focusSelection.clear();resetTrim();frames=[];draftCamera=null;activeKey=0;seek=null;
    $('duration').value=c?.travel??6;rig.value=c?.rig||'track';
    $('keyTools').hidden=false;$('rehearse').textContent='▶ 預覽';
    handheld=unpack({keys:c?.handheld||[]}).keys;
    $('useTake').hidden=handheld.length<2;
    if(home.open)home.close();
    if(!studioOn)toggleCam(true,true);
    else resetFrames();
    if(c){
      if(!quick||!openedHere){
        layoutFor(c.layout,c.sceneState);setLighting(c.lights);season(c.festive,c.festiveLit,c.seasonTree);
        airWanted=c.sound;playAir(airWanted);
      }
      focusKeys=(c.focusKeys||[]).map(k=>({...k}));focusSelection.clear();
      frames=unpack(c).keys;
      if(c.draft)draftCamera=unpack({keys:[c.draft]}).keys[0];
      activeKey=c.activeKey;inTime=c.inTime;outTime=c.outTime;editingShot=c.editingShot;
      $('shotName').value=c.shotName;$('updateShot').hidden=!editingShot;
      syncFrame();pinSelect(0);
      if(c.seek!=null)seekTo(c.seek);
      if(c.stage&&catalog[c.stage.id]?.actor&&!catalog[c.stage.id].seat)arm(catalog[c.stage.id],c.stage);
      if(c.instant&&(!quick||!openedHere)){
        recalledFrame={...c.instant,lens:unpack({keys:[c.instant.lens]}).keys[0]};
        if(c.selection){
          for(const i of c.selection.keys||[])if(frames[i])keyGroup.add(frames[i]);
          selectedEvent=events.find(e=>e.id===c.selection.event&&!blocked(e.actor))||null;
          rateOpen=!!selectedEvent&&c.selection.rateOpen;ratePoint=c.selection.ratePoint;
          refreshRail();
        }
      }
    }else if(r.shots.length)editShot(r.shots[0]);
    setupLens();syncTotal();rangeView(timeline());drawBoard();statusReel('');drawer.scrollTop=0;
    dirty=true;
    if(library)dock(true);
    currentJournal().current=editorSnapshot();
    if(r===scratch&&!initialStamp)initialStamp=draftStamp();
    saveProject();
  }
  function nextReel(){
    let n=1;
    while([...reels,...trash].some(r=>r.name==='分鏡板 '+String(n).padStart(2,'0')))n++;
    return freshReel(n);
  }
  let openedHere=false;
  async function openHome(library=false){
    if(home.open||studioOn)return;
    if(seatMotion||exchange||pressTime||drinkTime){notifyShot('等動作完成再開攝影機');return}
    if(document.pointerLockElement===gl)document.exitPointerLock();
    releaseStick();keys.clear();pointers.clear();openBlind(false);showOptions(false);
    await readyReel;
    if(studioOn||home.open)return;
    const prior=project?.camera;
    if(!openedHere||!prior||trash.includes(project)||!(Object.keys(prior.staticRoles||{}).length||prior.keys?.length||prior.events?.length||prior.focusKeys?.length||prior.lightClips?.length||project.shots?.length)){
      project=scratch=nextReel();initialStamp='';
    }
    studio.classList.add('large');
    $('bigCam').setAttribute('aria-label','返回平面圖');
    enterReel(project,library,true);openedHere=true;
  }
  async function moveReel(r,restore){
    if(restore&&r.trashedAt+retention<=Date.now()){await expireReels();showReels('bin');return}
    const source=restore?trash:reels,i=source.indexOf(r);
    if(i<0)return;
    if(!restore&&project===r&&studioOn)toggleCam(false);
    source.splice(i,1);
    if(restore){delete r.trashedAt;reels.unshift(r)}
    else{r.trashedAt=Date.now();trash.unshift(r);if(project===r)project=null}
    showReels(restore?'bin':'load');
    const done=await persist();
    await expireReels();
    $('rhNote').textContent=done?(restore?'已還原，可喺「載入分鏡板」開啟。':'已移至垃圾桶，30 日內可以還原。'):'未能寫入本機，變更只限本分頁。';
  }
  function showReels(page,origin=homePage){
    if(page==='create')createFrom=origin;
    homePage=page;
    const bin=page==='bin',list=$('rhList');
    $('homeTitle').textContent=({menu:'管理分鏡板',create:'建立新分鏡板',load:'載入分鏡板',bin:'垃圾桶'})[page];
    $('rhAdd').hidden=page!=='load';
    $('rhBack').setAttribute('aria-label',page==='create'&&createFrom==='load'?'返回載入分鏡板':'管理分鏡板');
    $('rhBack').hidden=page==='menu'||page==='create'&&createFrom==='toolbar';$('rhMenu').hidden=page!=='menu';
    $('rhForm').hidden=page!=='create';list.hidden=page!=='load'&&!bin;
    $('rhNote').textContent=page==='create'?'新分鏡板會由空白時間軸開始，原有分鏡板會保留喺呢個瀏覽器。':bin?'移入垃圾桶 30 日後自動刪除，連同所有鏡頭同本機影片快取。':'撳名稱繼續草稿，撳「載入存檔」回到上次手動儲存嗰一刻。資料只存喺呢個瀏覽器。';
    list.replaceChildren();home.scrollTop=0;
    if(page==='create'){$('rhName').value=nextReel().name;if(home.open){$('rhName').focus();$('rhName').select()}}
    if(list.hidden)return;
    const data=[...(bin?trash:reels)].sort((a,b)=>bin?b.trashedAt-a.trashedAt:(b.savedAt||0)-(a.savedAt||0));
    if(!data.length)list.textContent=bin?'垃圾桶係空嘅。':'未有分鏡板，請先建立新分鏡板。';
    for(const r of data){
      const row=document.createElement('div'),name=document.createElement(bin?'span':'button');
      const meta=document.createElement('small'),action=document.createElement('button');
      row.className='rhCard';name.textContent=r.name;
      const when=bin?'餘下 '+Math.ceil((r.trashedAt+retention-Date.now())/86400000)+' 日':r.savedAt?new Date(r.savedAt).toLocaleString('zh-HK',{month:'numeric',day:'numeric',hour:'2-digit',minute:'2-digit'}):'';
      meta.textContent=[r.shots.length+' 段',r.camera?r.camera.keys.length+' 個關鍵幀':'',when].filter(Boolean).join(' · ');
      name.append(meta);
      if(!bin)name.onclick=()=>{
        enterReel(r,fromLibrary);dock(true);
      };
      action.textContent=bin?'還原':'移至垃圾桶';
      action.setAttribute('aria-label',action.textContent+' '+r.name);
      action.onclick=()=>moveReel(r,bin);
      row.append(name);
      if(!bin&&r.saved){
        const saved=document.createElement('button'),date=new Date(r.saved.savedAt);
        saved.className='loadSaved';saved.textContent='載入存檔';
        saved.title='手動儲存 · '+date.toLocaleString('zh-HK');
        const note=document.createElement('small');
        note.textContent=date.toLocaleString('zh-HK',{month:'numeric',day:'numeric',hour:'2-digit',minute:'2-digit',second:'2-digit',hour12:false});
        name.title='繼續自動儲存嘅草稿';meta.textContent='草稿 · '+meta.textContent;
        saved.append(note);saved.onclick=()=>{
          if(project===r)checkpoint();
          Object.assign(r,structuredClone(r.saved));
          enterReel(r,fromLibrary);
          if(fromLibrary)dock(true);else dock(false);
          notifyShot('已載入手動存檔 · '+r.name);
        };
        row.append(saved);
      }
      row.append(action);list.append(row);
    }
  }
  $('rhClose').onclick=()=>home.close();
  $('rhBack').onclick=()=>showReels(homePage==='create'?createFrom:'menu');
  $('rhAdd').onclick=()=>showReels('create');
  $('rhNew').onclick=()=>showReels('create');
  $('rhLoad').onclick=()=>showReels('load');
  $('rhBin').onclick=()=>showReels('bin');
  $('rhForm').onsubmit=e=>{
    e.preventDefault();
    const r=nextReel();
    r.name=$('rhName').value.trim()||r.name;
    reels.unshift(r);enterReel(r);dock(false);
  };
  function sizeReel(){
    const h=studio.classList.contains('large')?$('monitor').clientHeight:host.clientHeight;
    drawer.style.setProperty('--reelH',h+'px');
  }
  new ResizeObserver(sizeReel).observe($('monitor'));
  new ResizeObserver(sizeReel).observe(host);
  async function dock(on){
    if(on)closeLights();
    releaseStick();if(!on&&reelBusy)stopReel();
    if(on){await readyReel;if(!studioOn)return;keys.clear()}
    drawer.hidden=!on;document.body.toggleAttribute('data-reel',on);
    $('openReel').setAttribute('aria-expanded',String(on));
    if(on){
      if(!$('reelSaved').textContent)persist();
      drawBoard();sizeReel();rangeView(timeline());
      if(rig.value==='gimbal')statusReel('先用手持模式預覽或錄影，停止後可編輯運鏡。');
    }
    dirty=true;
  }
  $('openReel').onclick=()=>{
    if(drawer.hidden)libraryMode=false;
    dock(drawer.hidden);
  };
  $('exitReel').onclick=()=>dock(false);
  function resetTrim(){
    inTime=0;outTime=null;editingShot=null;
    $('shotName').value='';$('updateShot').hidden=true;
    if(currentCamera())rangeView(timeline());
  }
  function rangeView(total){
    inTime=Math.min(inTime,Math.max(0,total-1/30));
    if(outTime!==null)outTime=T.MathUtils.clamp(outTime,inTime+1/30,total);
    const a=inTime,b=outTime??total;
    $('trimLine').style.setProperty('--l',100*a/total+'%');
    $('trimLine').style.setProperty('--r',100-100*b/total+'%');
    $('trimRead').textContent=a.toFixed(2)+' – '+b.toFixed(2)+'s';
    if(document.activeElement!==$('rIn'))$('rIn').value=+a.toFixed(3);
    if(document.activeElement!==$('rOut'))$('rOut').value=+b.toFixed(3);
    rail.style.setProperty('--cutL',100*a/total+'%');rail.style.setProperty('--cutR',100-100*b/total+'%');
    $('appendShot').title=$('addShot').title='加入 '+(b-a).toFixed(3)+' 秒鏡頭到分鏡板';
  }
  function mark(which,t){
    if(playing||reelBusy)return;
    const total=timeline();
    t=T.MathUtils.clamp(t,0,which==='a'?total-1/30:total);
    if(which==='a')inTime=Math.min(t,(outTime??total)-1/30);else outTime=Math.max(t,inTime+1/30);
    if((outTime??total)-inTime<1/30-.00001)statusReel('出點要比入點遲至少一格。');
    else statusReel('選段 '+((outTime??total)-inTime).toFixed(3)+' 秒');
    rangeView(total);
  }
  $('rMarkIn').onclick=()=>mark('a',positionTime());
  $('rMarkOut').onclick=()=>mark('b',positionTime());
  for(const [id,side] of [['rIn','a'],['rOut','b']]){
    $(id).onchange=e=>{const t=e.target.valueAsNumber;if(Number.isFinite(t)){mark(side,t);seekTo(t/timeline())}};
    $(id).onkeydown=e=>{if(e.key==='Enter')e.target.blur()};
  }
  $('clearRange').onclick=()=>{inTime=0;outTime=null;rangeView(timeline());statusReel('已選全段')};
  function sampleHandheld(){
    const at=step*seconds;
    if(handheld.length&&at-handheld.at(-1).at<.1&&step<1)return;
    const eye=cineCam.position.clone(),aim=cineCam.getWorldDirection(new T.Vector3()).multiplyScalar(2).add(eye);
    handheld.push({eye,aim,at,keyEase:'flow',manual:false,mm:10.125/Math.tan(T.MathUtils.degToRad(cineCam.fov/2)),bank:0,wait:0,aperture:cineCam.userData.aperture,focus:cineCam.userData.focus});
  }
  function endHandheld(){
    if(handheld.length<2)return;
    const travel=Math.max(1,handheld.at(-1).at);
    handheld.forEach(f=>f.u=f.at/travel);
    $('useTake').hidden=false;
    if(!drawer.hidden)statusReel('手持路徑已記錄，可載入關鍵幀。');
  }
  $('useTake').onclick=()=>{
    if(cameraBlocked()||playing||!handheld.length)return;
    resetTrim();loadPose({aspect:filmAspect,shutter:shutterSpeed,keys:handheld,travel:Math.max(1,handheld.at(-1).at),rig:'track',a:0});
    statusReel('已載入手持路徑，可剪輯及加入分鏡板。');
  };
  function sourceShot(){
    if(playing||rec)throw Error('先暫停運鏡再加入鏡頭。');
    if(rig.value==='gimbal')throw Error('請先預覽手持運鏡，停止後載入手持路徑。');
    const total=timeline(),a=inTime,b=Math.min(total,outTime??total);
    if(b-a<1/30-.00001)throw Error('出點要比入點遲至少一格。');
    return {motion:shotMove,aspect:filmAspect,shutter:shutterSpeed,sceneState:sceneState(),focusKeys:focusKeys.map(k=>({...k})),trackFlags,actorLock,staticRoles,parkedStage:stageSnapshot()||parkedStage,lightClips:cloneLights(lightClips),events:copyEvents(events),id:rid(),name:$('shotName').value.trim()||'Shot '+String(project.shots.length+1).padStart(2,'0'),
      a,b,total,travel:motionTime(),rig:rig.value,sound:airWanted,lights:{...lighting},festive,festiveLit,seasonTree,layout:encodeLayout(),
      keys:(frames.length?frames:[draftCamera]).map(f=>({...copyPose(f),u:f.u,at:f.at}))};
  }
  function unpack(shot){
    return {...shot,keys:shot.keys.map((f,i)=>{
      const before=shot.keys[i-1]?.ease??'both',after=f.ease??'both';
      const incoming=before==='out'||before==='both',outgoing=after==='in'||after==='both';
      const keyEase=f.keyEase??(incoming?(outgoing?'both':'in'):(outgoing?'out':'linear'));
      return {...f,keyEase,eye:new T.Vector3().copy(f.eye),aim:new T.Vector3().copy(f.aim)};
    })};
  }
  function loadPose(shot){
    shotMove=shotMotion(shot.motion??shotMove);
    shutterSpeed=shot.shutter||60;
    setFrameFormat(shot.aspect);
    focusKeys=(shot.focusKeys||[]).map(k=>({...k}));focusSelection.clear();
    rig.value=shot.rig;$('keyTools').hidden=false;
    $('duration').value=shot.travel;frames=unpack(shot).keys;activeKey=0;
    syncFrame();pinSelect(0);seekTo(shot.a/timeline());syncTotal();
  }
  function layoutFor(code,state){
    if(state?.actors){restoreScene(state);return}
    if(typeof code==='string'&&restoreLayout(code)){
      // Old layouts did not encode interactions. Never inherit a seat from another shot.
      for(const p of cast)Object.assign(p,{seat:null,sit:0,carry:false,sip:0});
      holder=null;placed=null;visitor.carry=false;
      syncTree();applyLayout(true);dirty=true;
    }
  }
  function editShot(shot){
    if(playing||reelBusy)return;
    releaseFrame();
    trackFlags=shot.trackFlags||{};loadRoles(shot);setActorLock(shot.actorLock??!!parkedStage);closeLights();lightClips=cloneLights(shot.lightClips);events=copyEvents(shot.events);arm(null);editingShot=shot.id;inTime=shot.a;outTime=shot.b;
    $('shotName').value=shot.name;$('updateShot').hidden=false;
    setLighting(shot.lights);season(!!shot.festive,shot.festiveLit!==false,shot.seasonTree);layoutFor(shot.layout,shot.sceneState);airWanted=shot.sound;playAir(airWanted);
    loadPose(shot);drawBoard();drawer.scrollTop=0;
    statusReel('編輯中 · 更新鏡頭會取代原段，加入鏡頭會另存新段。');
  }
  const removedMedia=new WeakMap();
  function releaseClip(shot){
    if([...project.saved?.shots||[],...project.saved?.takes||[]].some(s=>s.id===shot.id))return;
    const data=clipStore.get(shot.id);
    if(!removedMedia.has(shot))removedMedia.set(shot,data?Promise.resolve(data):storeFile('get',shot.id).catch(()=>null));
    clipStore.delete(shot.id);
    storeFile('delete',shot.id).catch(()=>{});
  }
  async function restoreMedia(entry){
    const data=await removedMedia.get(entry);
    if(!data||![...reels,...trash].some(r=>r.shots.includes(entry)||r.takes?.includes(entry)))return;
    storeFile('put',entry.id,data).catch(()=>notifyShot('未能還原影片快取'));
  }
  function addShot(replace){
    try{
      const shot=sourceShot(),i=project.shots.findIndex(s=>s.id===editingShot);
      const thumb=document.createElement('canvas');thumb.width=192;thumb.height=108;
      renderShot(shot,shot.a);
      thumb.getContext('2d').drawImage(screen,0,0,192,108);shot.thumb=thumb.toDataURL('image/jpeg',.76);
      if(replace&&i>=0){releaseClip(project.shots[i]);project.shots[i]=shot}
      else project.shots.push(shot);
      loadedSource=null;dirty=true;
      resetTrim();saveProject();drawBoard();
      const feedback=replace?'已更新鏡頭':'已加入分鏡板 · 第 '+project.shots.length+' 段';
      statusReel(feedback);notifyShot(feedback);
    }catch(e){statusReel(e.message);notifyShot(e.message)}
  }
  $('appendShot').onclick=()=>addShot(false);
  $('addShot').onclick=()=>addShot(false);
  $('updateShot').onclick=()=>addShot(true);
  function switchReel(r){
    if(playing||rec||reelBusy){$('reelProjects').value=project.id;statusReel('請先停止拍攝。');return}
    enterReel(r);drawer.scrollTop=0;
  }
  $('newReel').onclick=()=>{
    if(playing||rec||reelBusy)return;
    const r=nextReel();reels.push(r);switchReel(r);$('reelName').select()
  };
  $('reelName').onchange=e=>{project.name=e.target.value.trim()||project.name;saveProject();drawBoard()};
  $('reelProjects').onchange=e=>{
    if(e.target.value!=='manage')return switchReel(e.target.value===scratch?.id?scratch:reels.find(p=>p.id===e.target.value));
    e.target.value=project.id;
    if(playing||rec||reelBusy)return;
    fromLibrary=libraryMode;showReels('load');home.showModal();
  };
  home.addEventListener('close',()=>{if(studioOn)drawBoard()});
  $('storyTab').onclick=()=>{libraryMode=false;drawBoard();statusReel('')};
  $('libraryTab').onclick=()=>{libraryMode=true;drawBoard();statusReel('可逐段預覽及下載，或按目前次序打包。')};
  function reorder(i,j){
    const list=project.shots;
    if(i<0||j<0||i===j||j>=list.length||reelBusy)return;
    list.splice(j,0,list.splice(i,1)[0]);persist();drawBoard();
  }
  function drawTakes(){
    const list=$('localTakes');list.replaceChildren();
    list.hidden=!libraryMode||!project.takes?.length;
    if(list.hidden)return;
    for(const entry of project.takes){
      const row=document.createElement('div'),play=document.createElement('button'),del=document.createElement('button');
      row.className='rrow';
      play.textContent='▶ 錄影 · '+new Date(entry.at).toLocaleString('zh-HK',{month:'numeric',day:'numeric',hour:'2-digit',minute:'2-digit',second:'2-digit'});
      play.onclick=async()=>{
        try{const blob=await storeFile('get',entry.id);if(blob)reviewFile(blob,entry.name);else throw Error()}
        catch{statusReel('讀取唔到本機影片')}
      };
      del.textContent='移除';del.onclick=()=>{
        if(del.textContent==='移除'){del.textContent='確認移除';setTimeout(()=>del.textContent='移除',3000);return}
        project.takes=project.takes.filter(t=>t!==entry);
        releaseClip(entry);persist();drawTakes();
      };
      row.append(play,del);list.append(row);
    }
  }
  // Keep original recorded takes separate from regenerable storyboard renders.
  // Never reuse a pre-upgrade render for a shot with a through transition.
  const currentRender=shot=>shot.ready&&(shot.motionVersion===4||
    (!shot.keys.some((f,i)=>i>0&&i<shot.keys.length-1&&f.keyEase==='flow'&&!f.wait)&&
    (shot.motionVersion===3||
    !Object.entries(shot.trackFlags||{}).some(([id,v])=>catalog[id]?.actor&&v.off)&&
    (shot.motionVersion===2||shot.keys.length<2))));
  const exportIds=new Set();
  let selectionProject=null;
  function pickedShots(){return project.shots.filter(s=>exportIds.has(s.id))}
  function showSelection(){
    const n=pickedShots().length;
    $('renderAll').disabled=$('reelZip').disabled=!n||reelBusy;
    $('renderAll').textContent=n?'存入片庫 ('+n+')':'存入片庫';
    $('reelZip').textContent=n>1?'匯出 ZIP ('+n+')':n?'匯出 1 段':'請勾選鏡頭';
  }
  function drawBoard(){
    drawTakes();
    const list=project.shots,host=$('rShots');
    $('reelProjects').replaceChildren(...(scratch?[scratch,...reels]:reels).map(r=>new Option(r.name,r.id,false,r===project)),new Option("管理分鏡板 · 垃圾桶","manage"));
    $('reelName').value=project.name;
    $('openReel').title='分鏡板 · '+project.name;
    $('saveProject').title='儲存分鏡板「'+project.name+'」 · ⌘ / Ctrl S';
    $('storyTab').setAttribute('aria-pressed',!libraryMode);
    $('libraryTab').setAttribute('aria-pressed',libraryMode);
    $('shotEditor').hidden=libraryMode;
    $('rStats').textContent=list.length+' 段　'+list.reduce((sum,f)=>sum+f.b-f.a,0).toFixed(2)+' s';
    if(selectionProject!==project.id){exportIds.clear();selectionProject=project.id}
    const ids=new Set(list.map(s=>s.id));
    for(const id of exportIds)if(!ids.has(id))exportIds.delete(id);
    $('playReel').disabled=!list.length;showSelection();
    host.replaceChildren();
    if(!list.length&&libraryMode&&project.takes?.length)return;
    if(!list.length){host.innerHTML='<div class="blank">拖播放頭，用 I、O 設入點同出點，再撳「加入鏡頭」。</div>';return}
    list.forEach((shot,i)=>{
      const el=document.createElement('div');el.className='rcard';el.draggable=!libraryMode;
      if(editingShot===shot.id)el.dataset.active='';
      el.innerHTML='<div class="rrow"><img alt="" draggable="false"><div class="rinfo"><b></b><small></small></div></div><div class="rrow"></div>';
      el.querySelector('img').src=shot.thumb;
      el.querySelector('b').textContent=String(i+1).padStart(2,'0')+'　'+shot.name;
      el.querySelector('small').textContent=shot.a.toFixed(2)+' – '+shot.b.toFixed(2)+' s · '+(shot.b-shot.a).toFixed(2)+' s'+(currentRender(shot)?' · 已輸出':'');
      function button(txt,fn,off=false){
        const b=document.createElement('button');b.textContent=txt;b.onclick=fn;b.disabled=off;el.lastElementChild.append(b);return b;
      }
      const play=button('預覽',()=>choosePreview(shot));
      play.dataset.preview=shot.id;
      play.setAttribute('aria-label','預覽 '+shot.name);
      el.dataset.shot=shot.id;
      el.firstElementChild.title='預覽 '+shot.name;
      el.firstElementChild.onclick=()=>choosePreview(shot);
      const pick=document.createElement('label'),box=document.createElement('input');
      pick.className='pickShot';pick.title='選取鏡頭匯出';
      box.type='checkbox';box.className='exportCheck';box.checked=exportIds.has(shot.id);
      box.setAttribute('aria-label','選取 '+shot.name+' 匯出');
      el.toggleAttribute('data-export',box.checked);
      pick.onclick=e=>e.stopPropagation();
      box.onchange=()=>{
        if(box.checked)exportIds.add(shot.id);else exportIds.delete(shot.id);
        el.toggleAttribute('data-export',box.checked);showSelection();
      };
      pick.append(box);el.firstElementChild.prepend(pick);
      if(!libraryMode){
        button('編輯',()=>editShot(shot));
        button('上移',()=>reorder(i,i-1),i===0);
        button('下移',()=>reorder(i,i+1),i===list.length-1);
        const del=button('移除',()=>{
          if(del.textContent==='移除'){del.textContent='確認移除';setTimeout(()=>del.textContent='移除',3000);return}
          if(editingShot===shot.id)resetTrim();releaseClip(shot);list.splice(i,1);persist();drawBoard();
        });
      }else button(currentRender(shot)?'下載':'輸出並下載',()=>runBoard([shot],'one'));
      el.ondragstart=e=>{if(reelBusy){e.preventDefault();return}dragIndex=i;e.dataTransfer.setData('text/plain',String(i))};
      el.ondragend=()=>dragIndex=-1;
      el.ondragover=e=>{if(dragIndex>=0){e.preventDefault();el.classList.add('dragover')}};
      el.ondragleave=()=>el.classList.remove('dragover');
      el.ondrop=e=>{e.preventDefault();reorder(dragIndex,i);dragIndex=-1};
      host.append(el);
    });
  }
  function renderShot(shot,time){
    prepareOutput(shot);
    if(renderer.getContext().isContextLost())throw Error('顯示卡中斷，請等畫面恢復後再匯出。');
    if(loadedSource!==shot.id){
      setLighting(shot.lights);season(!!shot.festive,shot.festiveLit!==false,shot.seasonTree);layoutFor(shot.layout,shot.sceneState);loadedSource=shot.id;
    }
    positionActors(shot.events,time,staticRole(shot.events,shot.parkedStage),shot.trackFlags||{},shot.staticRoles);cast[3].rig?.wind(time);treeLights(time);sceneLighting(time,shot.trackFlags?.lights?.off?[]:shot.lightClips||[],shot.lights||lightDefault);
    const f=sample(time/shot.total,shot),[y,x]=angles(f);
    shotCam.userData.aperture=f.aperture??2.8;shotCam.userData.focus=f.focus||0;shotCam.position.copy(f.eye);
    const d=Math.PI/180;
    shotCam.rotation.set(x*d,-y*d,-f.bank*d,'YXZ');
    applyShotMovement(shotCam,time,shot.total,shot.motion,shot.keys);
    shotCam.fov=T.MathUtils.radToDeg(2*Math.atan(10.125/f.mm));shotCam.updateProjectionMatrix();
    const pin=pinLayer.visible,ratio=renderer.getPixelRatio(),w=gl.width,h=gl.height,a=Math.min(w,h*shotCam.aspect),b=a/shotCam.aspect;
    try{
      pinLayer.visible=false;
      renderer.setViewport(0,0,a/ratio,b/ratio);
      renderCamera(shotCam);
      outCtx.drawImage(gl,0,h-b,a,b,0,0,screen.width,screen.height);
      if(renderer.getContext().isContextLost())throw Error('顯示卡中斷，請等畫面恢復後再匯出。');
    }finally{
      renderer.setViewport(0,0,w/ratio,h/ratio);pinLayer.visible=pin;
    }
  }
  const repaint=()=>new Promise(resolve=>requestAnimationFrame(resolve));
  function stopReel(){reelCancel=true;if(reelBusy)abortConvert?.()}
  function checkStop(){if(reelCancel)throw Error('已停止')}
  const transport=$('clipBar'),clipScrub=$('clipSeek'),pauseClip=$('clipPlay');
  let previewControl=null,previewSession=null;
  function choosePreview(shot){
    if(!reelBusy)return runBoard([shot],'preview');
    if(previewSession&&!reelCancel)previewSession.next=shot;
  }
  function clipTime(t){
    const cs=Math.round(t*100);
    return [Math.floor(cs/6000),Math.floor(cs/100)%60,cs%100].map(n=>String(n).padStart(2,'0')).join(':').replace(/:(\d\d)$/,'.$1');
  }
  pauseClip.onclick=()=>previewControl?.toggle();
  clipScrub.oninput=()=>previewControl?.seek(clipScrub.valueAsNumber);
  clipScrub.onpointerdown=e=>{
    if(!previewControl)return;
    clipScrub.setPointerCapture(e.pointerId);
    previewControl.drag(true);
  };
  for(const type of ['pointerup','pointercancel','lostpointercapture'])clipScrub.addEventListener(type,()=>previewControl?.drag(false));
  // The bar is local to the trimmed clip. It never writes to the camera timeline.
  async function playPreview(shot,blob,prefix,lastClip){
    let video=null,url=null,paused=false,dragging=false,t=0,rate=1,clock=performance.now();
    let failed=false,lastDraw=-1,lastMediaTime=-1,progressAt=clock;
    const length=shot.b-shot.a,limit=T.MathUtils.clamp;
    const frozen=()=>paused||dragging;
    const timeLabel=$('clipTime');
    const show=()=>{
      if(!dragging)clipScrub.value=t;
      const label=(rate===1?'':rateLabel(rate)+' ')+clipTime(t)+' / '+clipTime(length);
      if(timeLabel.textContent!==label)timeLabel.textContent=label;
      clipScrub.setAttribute('aria-valuetext',label);
      const mode=paused?(t>=length?'重播':'播放'):'暫停';
      if(pauseClip.textContent!==mode)pauseClip.textContent=mode;
    };
    const dispose=()=>{
      if(!video)return;
      video.pause();video.removeAttribute('src');video.load();URL.revokeObjectURL(url);video=null;
    };
    function sync(){
      progressAt=clock=performance.now();
      if(video){
        playAir(false);
        if(rate>0)video.playbackRate=rate;
        if(frozen()||rate<0)video.pause();
        else video.play().catch(e=>{if(e.name!=='AbortError')failed=true});
      }else playAir(shot.sound&&!frozen());
      show();
    }
    function seek(at){
      if(!Number.isFinite(at))return;
      t=limit(at,0,length);
      progressAt=clock=performance.now();
      if(video){
        try{video.currentTime=Math.min(t,Number.isFinite(video.duration)?video.duration:t)}catch{failed=true}
      }
      show();
    }
    previewControl={
      seek,step:delta=>seek(t+delta),
      shuttle(sign){
        if(!sign){this.toggle();return}
        rate=nextRate(sign,paused?0:rate);
        if(rate<0&&t<=0)seek(length);
        if(rate>0&&t>=length)seek(0);
        paused=false;sync();
      },
      toggle(){
        if(paused)rate=1;
        if(paused&&t>=length)seek(0);
        paused=!paused;sync();
      },
      drag(on){if(on!==dragging){dragging=on;sync()}}
    };
    try{
      clipScrub.max=length;transport.hidden=false;
      $('clipName').textContent=prefix;
      if(blob){
        video=document.createElement('video');video.playsInline=true;
        url=URL.createObjectURL(blob);video.src=url;
      }
      sync();
      while(true){
        checkStop();
        if(previewSession?.next)return;
        const now=performance.now();
        if(video){
          if(rate<0&&!frozen()){
            // Reverse video by seeking on decoded frames, including on Safari.
            t=Math.max(0,t+(now-clock)*rate/1000);
            if(!video.seeking&&video.readyState>=2){
              outCtx.drawImage(video,0,0,screen.width,screen.height);lastDraw=video.currentTime;
              video.currentTime=t;
            }
          }
          if(video.currentTime!==lastMediaTime){lastMediaTime=video.currentTime;progressAt=now}
          if(failed||video.error||(!frozen()&&now-progressAt>5000)){
            dispose();sync();
          }else if(!video.seeking&&video.readyState>=2){
            if(!frozen()&&rate>0)t=limit(video.currentTime,0,length);
            if(lastDraw!==video.currentTime){outCtx.drawImage(video,0,0,screen.width,screen.height);lastDraw=video.currentTime}
          }
          if(video?.ended&&!frozen()&&rate>0)t=length;
        }
        if(!video){
          if(!frozen())t=limit(t+(now-clock)*rate/1000,0,length);
          if(t!==lastDraw){renderShot(shot,shot.a+t);lastDraw=t}
        }
        clock=now;show();
        if(!frozen()&&(rate<0?t<=0:t>=length)){
          if(rate>0&&!lastClip)return;
          if(rate<0)seek(0);
          paused=true;sync();
        }
        await repaint();
      }
    }finally{
      previewControl=null;dispose();transport.hidden=true;
    }
  }
  async function projectMovie(shot,prefix,record=false){
    const length=shot.b-shot.a;
    let stream,recorder,result;
    try{
      renderShot(shot,shot.a);
      if(record){
        if(!screen.captureStream||!window.MediaRecorder)throw Error('請用支援錄影嘅瀏覽器');
        stream=screen.captureStream(30);
        if(shot.sound&&audioBus)stream.addTrack(audioBus.stream.getAudioTracks()[0].clone());
        const mp4=stream.getAudioTracks().length?'video/mp4;codecs=avc1.42E01F,mp4a.40.2':'video/mp4;codecs=avc1.42E01F';
        const mime=[mp4,'video/webm;codecs=vp8','video/webm','video/mp4'].find(t=>MediaRecorder.isTypeSupported(t));
        recorder=new MediaRecorder(stream,{...(mime?{mimeType:mime}:{}),videoBitsPerSecond:6200000});
        const chunks=[];
        result=new Promise(resolve=>{
          recorder.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)};
          recorder.onstop=()=>resolve(new Blob(chunks,{type:recorder.mimeType||chunks[0]?.type}));
          recorder.onerror=()=>resolve(null);
        });
        recorder.start(1000);stream.getVideoTracks()[0].requestFrame?.();exportStage('即時錄製');
      }
      const start=performance.now();
      do{
        await repaint();checkStop();
        const t=(performance.now()-start)/1000;
        statusReel(prefix+' · '+Math.min(t,length).toFixed(2)+' / '+length.toFixed(2)+' s');
        if(t>=length)break;
        renderShot(shot,t+shot.a);
      }while(true);
      if(record){
        exportStage('收尾錄製');
        recorder.stop();
        const blob=await result;
        if(!blob||blob.size<512)throw Error('未收到影片，請重試。');
        return blob;
      }
    }finally{
      if(recorder?.state==='recording')recorder.stop();
      stream?.getTracks().forEach(t=>t.stop());
    }
  }
  async function encodeReel(shot,prefix){
    if(mobile||!window.VideoEncoder||!window.VideoFrame||shot.sound&&(!window.AudioEncoder||!window.AudioData))
      return projectMovie(shot,prefix,true);
    await nativeProbe;checkStop();
    if(nativeMP4.video&&(!shot.sound||nativeMP4.audio)){
      try{return await encodeFrames(shot,prefix,'mp4')}
      catch(error){
        checkStop();
        if(renderer.getContext().isContextLost())throw error;
        console.warn('FM1: direct MP4 failed, using WebM',error.message);
        statusReel(prefix+' · 改用相容格式重新輸出');
      }
    }
    const {video,audio}=codecs.webm;
    if(!(await VideoEncoder.isConfigSupported(video)).supported||shot.sound&&!(await AudioEncoder.isConfigSupported(audio)).supported)
      return projectMovie(shot,prefix,true);
    return encodeFrames(shot,prefix,'webm');
  }
  async function encodeFrames(shot,prefix,format){
    const ms=Math.round((shot.b-shot.a)*1000),count=Math.max(1,Math.ceil((shot.b-shot.a)*30-1e-6));
    const writer=movieWriter(format,screen);
    let failure,encoder,audio;
    const fail=e=>failure=e;
    try{
      encoder=new VideoEncoder({output:writer.video,error:fail});encoder.configure({...codecs[format].video,width:screen.width,height:screen.height});
      for(let i=0;i<count;i++){
        checkStop();if(failure)throw failure;
        renderShot(shot,shot.a+i/30);
        const frame=new VideoFrame(screen,{timestamp:Math.round(i*1e6/30),duration:Math.round(1e6/30)});
        try{encoder.encode(frame,{keyFrame:i%60===0})}finally{frame.close()}
        statusReel(prefix+' · '+Math.round(100*(i+1)/count)+'%');
        if(i%30===0)exportStage('畫面 '+Math.round(100*i/count)+'%');
        await drain(encoder,2);
        await repaint();
      }
      exportStage('收尾編碼');
      await encoder.flush();checkStop();
      if(failure)throw failure;
      if(writer.frames!==count)throw Error('畫格不齊全（'+writer.frames+' / '+count+'）');
      encoder.close();
      if(shot.sound&&bed?.buffer){
        audio=new AudioEncoder({output:writer.audio,error:fail});audio.configure(codecs[format].audio);
        await encodeRoomTone(audio,Math.round(shot.a*24000),ms,checkStop);
        if(failure)throw failure;
        audio.close();
      }
      statusReel(prefix+' · 整理畫格…');exportStage('封裝影片');
      await repaint();checkStop();
      return writer.file(ms);
    }finally{
      for(const e of [encoder,audio])if(e&&e.state!=='closed')e.close();
    }
  }
  // ZIP store mode keeps the encoded video untouched and names files in storyboard order.
  async function archiveClips(files){
    const little=(...ns)=>Uint8Array.from(ns.flatMap(([n,size=2])=>Array.from({length:size},(_,j)=>n>>>(8*j)&255)));
    const crcTable=Uint32Array.from({length:256},(_,i)=>{
      for(let k=0;k<8;k++)i=i&1?0xedb88320^(i>>>1):i>>>1;
      return i;
    });
    const parts=[],directory=[];
    let offset=0;
    for(const {name,blob} of files){
      if(offset+blob.size>0xffff0000||files.length>65535)throw Error('ZIP 太大，請逐段下載。');
      let crc=-1;
      for(let pos=0;pos<blob.size;pos+=1048576){
        checkStop();const bytes=new Uint8Array(await blob.slice(pos,pos+1048576).arrayBuffer());
        for(let j=0;j<bytes.length;j++)crc=crcTable[(crc^bytes[j])&255]^(crc>>>8);
      }
      const path=new TextEncoder().encode(name);
      const meta=little([20],[0x800],[0],[0],[33],[~crc,4],[blob.size,4],[blob.size,4],[path.length],[0]);
      const file=new Blob([little([0x04034b50,4]),meta,path,blob]);
      directory.push(little([0x02014b50,4],[20]),meta,little([0],[0],[0],[0,4],[offset,4]),path);
      parts.push(file);offset+=file.size;
    }
    const dir=new Blob(directory);
    return new Blob([...parts,dir,little([0x06054b50,4],[0],[0],[files.length],[files.length],[dir.size,4],[offset,4],[0])],{type:'application/zip'});
  }
  const cleanName=s=>s.replace(/[^\p{L}\p{N} _.-]+/gu,'_').slice(0,56).trim()||'FM1';
  // Keep a single prepared file alive until the user chooses a destination.
  const saveBox=$('exportBox'),localSave=$('localSave'),systemSave=$('systemSave'),direct=$('directSave');
  let prepared=null,writing=false,lastExport=null;
  function showExportTools(){$('lastSave').hidden=!lastExport}
  $('lastSave').onclick=()=>{if(lastExport&&!reelBusy)offer(lastExport.blob,lastExport.name)};
  try{
    const broken=JSON.parse(localStorage.getItem(traceKey)||'null');
    if(broken){
      $('crashText').textContent='上次匯出'+(broken.format?' '+broken.format.toUpperCase():'')+'喺「'+broken.stage+'」中斷。';
      $('crashNote').hidden=false;
      console.warn('FM1: previous export stopped at',broken.stage,broken.format);
    }
  }catch{}
  $('crashClose').onclick=()=>{$('crashNote').hidden=true;exportStage(null)};
  function offer(blob,name){
    const previous=direct.getAttribute('href');
    if(previous)setTimeout(()=>URL.revokeObjectURL(previous),30000);
    lastExport={blob,name};showExportTools();
    const type=blob.type.split(';')[0];
    prepared=new File([blob],name,{type});
    direct.href=URL.createObjectURL(blob);direct.download=name;
    localSave.hidden=typeof window.showSaveFilePicker!=='function';
    systemSave.hidden=true;
    try{systemSave.hidden=!navigator.canShare?.({files:[prepared]})}catch{}
    $('exportTitle').textContent=type==='application/zip'?'ZIP 已準備好':'影片已準備好';
    $('exportInfo').textContent=name+' · '+(blob.size/1048576).toFixed(2)+' MB';
    $('saveInfo').textContent=localSave.hidden?(systemSave.hidden?'下載位置由瀏覽器設定決定。':'撳「分享 / 儲存」揀儲存位置。'):'撳「另存為」揀儲存位置。';
    saveBox.showModal();
  }
  function saving(on){
    writing=on;localSave.disabled=systemSave.disabled=$('saveClose').disabled=on;
    direct.hidden=on;
  }
  localSave.onclick=async()=>{
    if(!prepared||writing)return;
    const file=prepared,ext=file.name.slice(file.name.lastIndexOf('.'));
    saving(true);
    try{
      const handle=await window.showSaveFilePicker({suggestedName:file.name,types:[{description:ext.slice(1).toUpperCase(),accept:{[file.type]:[ext]}}]});
      $('saveInfo').textContent='儲存中…';
      const stream=await handle.createWritable();
      await file.stream().pipeTo(stream);
      $('saveInfo').textContent='已儲存 '+handle.name;
    }catch(e){
      $('saveInfo').textContent=e.name==='AbortError'?'已取消，可以再揀位置。':'未能寫入，請再揀位置或用「下載」。';
    }finally{saving(false)}
  };
  systemSave.onclick=async()=>{
    if(!prepared||writing)return;
    saving(true);
    try{await navigator.share({files:[prepared]})}
    catch(e){if(e.name!=='AbortError')$('saveInfo').textContent='未能分享，請用「下載」。'}
    finally{saving(false)}
  };
  $('saveClose').onclick=()=>saveBox.close();
  saveBox.oncancel=e=>{if(writing)e.preventDefault()};
  saveBox.onclose=()=>{
    if(saveBox.open)return;
    const url=direct.href;direct.removeAttribute('href');prepared=null;
    setTimeout(()=>URL.revokeObjectURL(url),30000);
  };
  async function runBoard(list,mode){
    if(reelBusy||!list.length)return;
    if(playing||rec){statusReel('先暫停運鏡或完成錄影。');return}
    const previousLighting=lighting,previousSeason=[festive,festiveLit,seasonTree],before=encodeLayout(),beforeState=sceneState(),sound=airOn,files=[],preview=mode==='preview';
    const controls=[...drawer.querySelectorAll('input,button,select')].filter(el=>!el.disabled&&el.id!=='rStop'&&!el.closest('#clipBar')&&!(preview&&el.hasAttribute('data-preview')));
    const prior=studio.inert;
    releaseStick();reelCancel=false;reelBusy=true;studio.inert=true;keys.clear();host.inert=true;
    screen.hidden=false;controls.forEach(b=>b.disabled=true);$('rStop').hidden=false;
    let memoryOnly=false,readyFile=null;
    previewSession=preview?{next:null}:null;
    const queue=list.slice();
    let current='';
    if(!preview){lastExport=null;showExportTools();exportStage('準備',mode==='render'?'render':boardType.value);await nativeProbe}
    try{
      for(let i=0;i<queue.length||previewSession?.next;i++){
        checkStop();
        if(previewSession?.next){
          // Finish the old player before opening another, even after rapid clicks.
          queue.splice(i,queue.length,previewSession.next);
          previewSession.next=null;loadedSource=null;
        }
        const shot=queue[i],index=project.shots.indexOf(shot);
        const prefix=(preview&&index>=0?(index+1)+' / '+project.shots.length:(i+1)+' / '+list.length)+'　'+shot.name;
        if(preview)for(const card of $('rShots').children)card.toggleAttribute('data-active',card.dataset.shot===shot.id);
        statusReel(prefix);
        current=shot.name;
        const clip=unpack(shot);prepareOutput(shot);
        layoutFor(shot.layout,shot.sceneState);
        season(!!shot.festive,shot.festiveLit!==false,shot.seasonTree);
        if(treeGroup.visible){await treeLoad;checkStop()}
        let blob=currentRender(shot)&&clipStore.get(shot.id);
        if(!blob&&currentRender(shot)&&(!preview||libraryMode)){try{blob=await storeFile('get',shot.id)}catch{}}
        checkStop();
        // An older VP8 render would need FFmpeg. Rendering it again natively is safer.
        if(blob&&!preview&&boardType.value==='mp4'&&nativeMP4.video&&(!shot.sound||nativeMP4.audio)&&!mobile&&!await nativeH264(blob))blob=null;
        checkStop();
        if(preview){
          if(!previewSession.next)await playPreview(clip,libraryMode?blob:null,prefix,i===queue.length-1);
          continue;
        }
        playAir(shot.sound);
        if(!blob){
          if(!filmSize){filmSize=true;resize()}
          try{blob=await encodeReel(clip,prefix)}
          catch(error){
            checkStop();
            if(renderer.getContext().isContextLost()||!screen.captureStream||!window.MediaRecorder||mobile||!window.VideoEncoder)throw error;
            statusReel(prefix+' · 改用即時錄製');
            blob=await projectMovie(clip,prefix,true);
          }
          checkStop();
          statusReel(prefix+' · 儲存片段…');exportStage('儲存片段');
          await repaint();checkStop();
          try{await storeFile('put',shot.id,blob)}
          catch{clipStore.set(shot.id,blob);memoryOnly=true}
          shot.ready=true;shot.motionVersion=4;await persist();
        }
        if(mode==='one'||mode==='zip'){
          await repaint();checkStop();
          blob=await transcode(blob,boardType.value,m=>statusReel(prefix+' · '+m));checkStop();
          if(mode==='zip'&&files.reduce((n,f)=>n+f.blob.size,0)+blob.size>=0xffff0000)throw Error('ZIP 超過 4 GB，已輸出嘅片段可以喺片庫逐段下載。');
        }
        const ext='.'+boardType.value;
        const name=String(project.shots.indexOf(shot)+1).padStart(2,'0')+' - '+cleanName(shot.name)+ext;
        if(mode==='one'||mode==='zip')files.push({name,blob});
      }
      checkStop();
      if(mode==='one')readyFile=files[0];
      if(mode==='zip'){
        statusReel('正在打包…');exportStage('打包 ZIP');const bundle=await archiveClips(files);checkStop();
        readyFile={blob:bundle,name:cleanName(project.name)+'.zip'};
      }
      if(!preview){libraryMode=true;exportIds.clear()}
      if(mode!=='one')drawer.scrollTop=0;
      statusReel(preview?'預覽完成':memoryOnly?'已輸出，空間不足，請離開前下載。':'已輸出 '+list.length+' 段 · 可喺片庫下載');
    }catch(e){
      if(!preview&&!reelCancel)console.warn('FM1: export failed',e.name,e.message);
      statusReel(reelCancel?'已停止 · 完成咗嘅片段已保留':(current&&!preview?current+'：':'')+(e.message||'未能完成，請重試。'));
    }
    finally{
      if(!preview)exportStage(null);
      previewSession=null;screen.hidden=true;controls.forEach(b=>b.disabled=false);$('rStop').hidden=true;
      reelBusy=false;loadedSource=null;studio.inert=prior;host.inert=false;
      if(filmSize){filmSize=false;resize()}
      syncClipboard();actorVisibility(trackFlags);
      setLighting(previousLighting);season(...previousSeason);playAir(sound);layoutFor(before,beforeState);drawBoard();dirty=true;
      if(leaveAfterReel){leaveAfterReel=false;toggleCam(false)}
      else if(readyFile){
        try{offer(readyFile.blob,readyFile.name)}
        catch(e){statusReel('開唔到儲存視窗，請喺片庫重新下載。')}
      }
    }
  }
  $('rStop').onclick=stopReel;
  $('previewTrim').onclick=()=>{try{runBoard([sourceShot()],'preview')}catch(e){statusReel(e.message)}};
  $('renderAll').onclick=()=>runBoard(pickedShots(),'render');
  $('playReel').onclick=()=>runBoard(project.shots,'preview');
  $('reelZip').onclick=()=>{
    const items=pickedShots();
    if(items.length)runBoard(items,items.length===1?'one':'zip');
  };

  // REEL END
  const observer = new ResizeObserver(resize);
  observer.observe(host);
  status.textContent='準備畫面…';
  resize();
  $('walkLayout').onclick=()=>{
    if(tree.enabled&&selected===tree){
      const target=pos(tree.x,tree.y,.93);
      const here=safeSpot(pos(tree.x+.3,tree.y-2.05,1.23));
      choose('walk',[here,target,'聖誕樹',61]);
    }else choose('front');
  };
  $('mobileEdit').onclick=()=>choose('edit');
  const initialURL=new URL(location.href);
  // Retire previously shared camera startup URLs, retaining layout hashes.
  if(initialURL.searchParams.get('view')==='cinema'){
    initialURL.searchParams.delete('view');
    try{history.replaceState(history.state,'',initialURL.href)}catch{}
  }
  const initialView=$('quickLook').dataset.view||initialURL.searchParams.get('view');
  choose(initialView==='doorplan' || initialView==='edit' || initialView==='plan' || initialView==='overview' || Object.hasOwn(views,initialView) ? initialView : 'front');

  if(initialView==='walls'){choose('edit');$('editWalls').onclick()}
  gl.addEventListener('webglcontextlost',e=>{e.preventDefault();window.showStill()});
  gl.addEventListener('webglcontextrestored',()=>{
    allowHD=false;
    for(const {rig} of cast){
      if(!rig)continue;
      if(rig.atlas.image!==rig.originalImage)swapAtlas(rig,rig.originalImage);
      ensureBaseAtlas(rig);
    }
    dirty=true;$('quickLook').hidden=true;
  });
  let last = 0;
  const direction = new T.Vector3();
  const side = new T.Vector3();
  const move = new T.Vector3();
  // Save edit boundaries, not render frames. Media payloads are never copied into the history.
  const journals=new WeakMap();
  let restoring=false,editTimer=0;
  function currentJournal(){
    if(!journals.has(project))journals.set(project,{past:[],future:[],current:null});
    return journals.get(project);
  }
  function editorSnapshot(){
    const camera=snapshotCamera(true);
    const {activeKey,seek,events:paths,...content}=camera;
    content.clips=paths.map(({id,start,end,actor,curve})=>[id,start,end,actor,curve]);
    const list=project.shots.slice(),takes=(project.takes||[]).slice();
    const signature=JSON.stringify([project.name,content,list.map(s=>s.id),takes.map(t=>t.id)]);
    return {signature,camera,list,takes,name:project.name,selected:selectedEvent?.id,rateOpen,ratePoint};
  }
  function checkpoint(){
    clearTimeout(editTimer);
    if(!studioOn||!project||playing||countdown||reelBusy||restoring)return;
    const journal=currentJournal(),next=editorSnapshot();
    if(journal.current&&journal.current.signature!==next.signature){
      journal.past.push(journal.current);
      if(journal.past.length>5)journal.past.shift();
      journal.future.length=0;
    }
    journal.current=next;
  }
  function queueCheckpoint(wait=0){
    if(!studioOn||!project||playing||countdown||reelBusy||restoring||editPointers.size)return;
    clearTimeout(editTimer);editTimer=setTimeout(checkpoint,wait);
  }
  function applyHistory(forward){
    if(quickPlan)quickMode(false);
    if(reelBusy||rec||movement)return notifyShot('請先停止錄製或播放');
    if(countdown){cancelCount();return}
    if(playing)seekTo(playFraction());
    document.activeElement?.blur();
    checkpoint();
    const h=currentJournal(),from=forward?h.future:h.past,to=forward?h.past:h.future;
    if(!from.length)return notifyShot(forward?'冇可以重做嘅修改':'冇可以復原嘅修改');
    const prev=from.pop(),open=!drawer.hidden,mode=libraryMode;
    to.push(h.current);
    restoring=true;
    try{
      const old=[...project.shots,...project.takes||[]];
      project.name=prev.name;project.shots=prev.list.slice();project.takes=prev.takes.slice();
      const restored=[...project.shots,...project.takes];
      for(const entry of old)if(!restored.includes(entry))releaseClip(entry);
      for(const entry of restored)if(!old.includes(entry))restoreMedia(entry);
      project.camera=prev.camera;
      enterReel(project);
      libraryMode=mode;
      if(open)drawBoard();
      selectedEvent=events.find(e=>e.id===prev.selected)||null;
      rateOpen=prev.rateOpen;ratePoint=prev.ratePoint;paintEvents();
      h.current=editorSnapshot();
      notifyShot((forward?'已重做':'已復原')+' · 餘下 '+from.length+' 步');
    }finally{restoring=false}
  }
  // Scene edits in walking mode have their own bounded history. Free POV navigation
  // and transient actions such as drinking are not edits to the scene.

  function worldState(){
    return {bikes:bikePlacement(),office:chairState(office),people:cast.map(({x,y,r,pose,lastPose,ride})=>({x,y,r,pose,lastPose,ride})),lights:{...lighting},
      festive,festiveLit,seasonTree,treeLit:tree.lit,air:airWanted};
  }
  function finishWorld(){
    if(!worldBefore)return;
    if(!studioOn&&!overview&&JSON.stringify(worldBefore)!==JSON.stringify(worldState())){
      worldPast.push(worldBefore);if(worldPast.length>5)worldPast.shift();worldFuture.length=0;
    }
    worldBefore=null;
  }
  function startWorld(){
    if(studioOn||overview||seatMotion||exchange||pressTime||drinkTime||holder||cast.some(p=>p.seat))return;
    finishWorld();worldBefore=worldState();
  }
  function walkHistory(forward){
    if(seatMotion||exchange||pressTime||drinkTime||holder||cast.some(p=>p.seat))return;
    finishWorld();
    const from=forward?worldFuture:worldPast,to=forward?worldPast:worldFuture;
    if(!from.length)return;
    keys.clear();releaseStick();stride=gait=0;
    to.push(worldState());const v=from.pop();
    restoreBikes(v.bikes);Object.assign(office,v.office);showChair();
    cast.forEach((p,i)=>{Object.assign(p,v.people[i]);placeActor(p)});
    if(player)camera.position.set(player.x,1.44+streetLevel(-player.y,player.x),-player.y);
    tree.lit=v.treeLit;season(v.festive,v.festiveLit,v.seasonTree);treeLights(0);
    setLighting(v.lights);airWanted=v.air;playAir(v.air);playerUI();dirty=true;
    notifyShot(forward?'已重做':'已復原');
  }
  // Group holds, orbit drags, slider drags and wheel bursts into single edits.
  const editPointers=new Set();
  window.addEventListener('pointerdown',ev=>{
    if(!studioOn&&!overview){if(!editPointers.size)startWorld();editPointers.add(ev.pointerId);return}
    if(!studioOn||countdown||playing||reelBusy)return;
    if(!editPointers.size)checkpoint();
    editPointers.add(ev.pointerId);
  },true);
  for(const type of ['pointerup','pointercancel'])window.addEventListener(type,ev=>{
    editPointers.delete(ev.pointerId);
    if(!editPointers.size)queueCheckpoint();
  },true);
  window.addEventListener('blur',()=>{editPointers.clear();queueCheckpoint()});
  window.addEventListener('wheel',()=>queueCheckpoint(320),true);
  window.addEventListener('click',()=>{if(!editPointers.size)queueCheckpoint()},true);
  window.addEventListener('change',()=>{if(!editPointers.size)queueCheckpoint()},true);
  window.addEventListener('keyup',ev=>{
    if(!ev.metaKey&&!ev.ctrlKey&&!editPointers.size&&!keys.size)queueCheckpoint();
  });
  window.addEventListener('keydown',ev=>{
    if(ev.isComposing||home.open||$('exportBox').open||take.open||$('motionBox').open||ev.target?.closest?.('input:not([type=range]),textarea,[contenteditable=true]'))return;
    const shortcut=(ev.ctrlKey||ev.metaKey)&&!ev.altKey&&ev.key.toLowerCase()==='z';
    if(!studioOn){
      if(ev.target?.closest?.('input:not([type=range]),textarea,[contenteditable=true]'))return;
      if(shortcut&&(!overview||editing)){
        ev.preventDefault();ev.stopImmediatePropagation();
        if(!ev.repeat){
          if(editing){finishEdit();playback(ev.shiftKey?redo:undo,ev.shiftKey?undo:redo)}
          else walkHistory(ev.shiftKey);
        }
      }else if(!ev.repeat&&!keys.size&&!editPointers.size)startWorld();
      return;
    }
    if((ev.metaKey||ev.ctrlKey)&&!ev.altKey&&ev.key.toLowerCase()==='z'){
      if(ev.target?.closest?.('input:not([type=range]):not([type=number]),textarea,[contenteditable=true]'))return;
      ev.preventDefault();ev.stopImmediatePropagation();
      if(!ev.repeat)applyHistory(ev.shiftKey);
      return;
    }
    if(!ev.repeat&&!keys.size&&!editPointers.size&&!ev.target?.matches?.('input,textarea,select')&&
      !['Control','Meta','Alt','Shift'].includes(ev.key))checkpoint();
  },true);
  $('camUndo').onclick=()=>applyHistory(false);
  $('camRedo').onclick=()=>applyHistory(true);
  function flyKey(dt){
    if(aerialOn&&![...keys].some(k=>'wasdeq'.includes(k))&&!steering.lengthSq())flightAge=0;
    if(quickPlan)return;
    if(studioOn&&staged&&!playing){
      if(recalledFrame)return;
      if(staged.hold){
        if(!keys.size&&!steering.lengthSq()&&!staged.value.drinking&&!staged.value.push&&!staged.value.rise)return;
        staged.hold=false;delete staged.value.joints;
      }
      camActStep(staged.value,dt);
      if(!reelBusy&&(keys.size||steering.lengthSq()||staged.value.gait))stepPerformer(staged,dt);
      return;
    }
    if(studioOn&&(!playing||rec&&!live)&&!reelBusy&&([...keys].some(k=>k!=='shift')||steering.lengthSq())){
      const f=takeMotion?null:editPose();if(!f&&!takeMotion)return;
      if(takeMotion)cineCam.getWorldDirection(direction);
      else direction.subVectors(f.aim,f.eye);
      direction.y=0;
      if(direction.lengthSq()<1e-10)direction.set(0,0,-1);
      direction.normalize();
      side.set(-direction.z,0,direction.x);
      move.copy(direction).multiplyScalar(Number(keys.has('w'))-Number(keys.has('s'))-steering.y);
      move.addScaledVector(side,Number(keys.has('d'))-Number(keys.has('a'))+steering.x);
      move.y=Number(keys.has('e'))-Number(keys.has('q'));
      if(move.lengthSq()){
        if(aerialOn&&!takeMotion){
          if(!f.manual)aimAngles(f,...angles(f));
          const next=aerialStep({x:f.eye.x,y:f.eye.y,z:f.eye.z,pan:f.yaw*Math.PI/180},{
            right:Number(keys.has('d'))-Number(keys.has('a'))+steering.x,
            forward:Number(keys.has('w'))-Number(keys.has('s'))-steering.y,
            lift:move.y,held:flightAge,fast:keys.has('shift')
          },dt,{speed:3.2,bounds:cameraBounds});
          flightAge=next.held;
          movePin(f.eye,next.pose.x,next.pose.y,next.pose.z);pinSelect(0);dirty=true;return;
        }
        move.clampLength(0,1).multiplyScalar(dt*(keys.has('shift')?2.35:.88));
        if(takeMotion){
          const o=takeMotion;
          o.changed=true;
          const p=cineCam.position;
          o.offset.add(move);
          o.offset.y+=T.MathUtils.clamp(p.y+move.y,.055,12)-p.y-move.y;
          dirty=true;return;
        }
        const {x,y,z}=f.eye;
        if(!f.manual)aimAngles(f,...angles(f));
        movePin(f.eye,T.MathUtils.clamp(x+move.x,-11.91,6.6),T.MathUtils.clamp(y+move.y,.055,12),T.MathUtils.clamp(z+move.z,-7.2,7.5));
        pinSelect(0);
      }
    }
  }
  function panLayout(dt){
    if(!(editing||quickPlan)||!plan||dragItem||!keys.size)return;
    const dx=Number(keys.has('d'))-Number(keys.has('a')),dz=Number(keys.has('s'))-Number(keys.has('w'));
    if(!dx&&!dz)return;
    const speed=3.15*span*dt/Math.hypot(dx,dz);
    center.x=T.MathUtils.clamp(center.x+dx*speed,-11.91,6.60);
    center.z=T.MathUtils.clamp(center.z+dz*speed,-7.45,3.1);
    orbit();
  }
  let breezeAt=0;
  const headPoint=new T.Vector3();
  function tick(now) {
    const dt = Math.min((now-last)*.001,.035);
    last = now;
    stepDoors(dt);occupy(dt);if(!studioOn&&!overview&&!seatMotion)rotateSeated(subject(),dt);
    panLayout(dt);flyKey(dt);
    if(!studioOn&&!overview&&!livePause&&player)advancePlayer(dt);
    if ((keys.size || steering.lengthSq()) && !overview&&!livePause&&(live||(!studioOn&&!player&&!subject().seat&&!seatMotion&&!exchange&&!pressTime))) {
      camera.getWorldDirection(direction);
      direction.y = 0;
      direction.normalize();
      side.set(-direction.z,0,direction.x);
      move.set(0,0,0);
      move.addScaledVector(direction, Number(keys.has('w'))-Number(keys.has('s'))-steering.y);
      move.addScaledVector(side, Number(keys.has('d'))-Number(keys.has('a'))+steering.x);
      const onStep=!live&&Math.abs(camera.position.x)<2.08&&treads.some(o=>Math.abs(o.edge-camera.position.z)<.3);
      const speed = slowWalk?.38:onStep?(keys.has('shift')?1.08:.92):keys.has('shift')?2.35:1.09;
      move.clampLength(0,1).multiplyScalar(dt*speed);
      const {x,y,z} = camera.position;
      if (pushStep(camera,x+move.x,z,live)) camera.position.x += move.x;
      if (pushStep(camera,camera.position.x,z+move.z,live)) camera.position.z += move.z;
      const heightStep = Number(keys.has('e'))-Number(keys.has(live?'q':'c'));
      const floor=streetLevel(camera.position.z,camera.position.x);
      camera.position.y=T.MathUtils.clamp(y+floor-streetLevel(z,x)+dt*(keys.has("shift")?3:1.25)*heightStep,.055+floor,12+floor);
      if (camera.position.z !== z || camera.position.x !== x) {
        details.value = '';
        const depth = -camera.position.z;
        caption.textContent = camera.position.x>5.05+liftSetback?'𨋢廂':camera.position.x< -8.1?'方形房間':depth<0 ? '街市走廊' : depth<1 ? '門口' : depth<3.1 ? '凍櫃通道' : '舖尾';
        document.querySelector('[data-view][aria-pressed="true"]')?.setAttribute('aria-pressed','false');
      }
      if(live){alt.value=camera.position.y;$('altValue').textContent=camera.position.y.toFixed(2)+' m'}
      if (camera.position.x !== x || camera.position.z !== z || camera.position.y !== y) dirty = true;
    }

    stepCam(dt,now);treeTick(now);
    updateGate(dt);
    if(strip.visible&&!reelBusy&&(!studioOn||chosenLight&&!playing)&&now-lastFx>70){
      lastFx=now;lightFx(playing?positionTime():now/1000);
      if((displayedLight||lighting).mode!=='solid')dirty=true;
    }
    updateWater(dt);updateActions();if(studioOn)actionHud();
    if(!reelBusy&&cast[3].rig&&(studioOn?staged:!overview)&&!document.hidden&&now-breezeAt>(mobile?100:60)){
      breezeAt=now;
      const view=studioOn||player?third:camera;
      headPoint.copy(cast[3].rig.visual.position);headPoint.y+=1.55;
      if(view.position.distanceToSquared(headPoint)<18){
        headPoint.project(view);
        if(Math.abs(headPoint.x)<1.15&&Math.abs(headPoint.y)<1.15&&Math.abs(headPoint.z)<1)dirty=true;
      }
    }
    if(dragItem?.pick.actor)carryVisual(now);
    if(filmLook&&!cpu&&!mobile&&!document.hidden&&!overview&&!reelBusy&&now-lastDust>100){
      lastDust=now;dirty=true;
    }
    if (dirty&&!reelBusy) {
      if(!studioOn)cast[3].rig?.wind(now/1000);
      if(!quickPlan)renderMonitor();
      if(quickPlan||!studioOn||!studio.classList.contains('large'))renderMain();
      dirty = false;
    }
    requestAnimationFrame(tick);
  }
  if(new URLSearchParams(location.search).get('look')==='film')useQuality(true);
  renderMain();
  $('quickLook').hidden=true;
  status.hidden=true;
  requestAnimationFrame(tick);
  window.fm1Ready=true;
  async function loadPair(list){for(const p of list)await fetchActor(p)}
  void loadPair([cast[0],cast[2]]);void loadPair([cast[1],cast[3]]);
}

main().catch(error => {
  console.error(error);
  window.showStill();
  status.dataset.error = error.message;
});

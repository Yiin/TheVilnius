// Every pass in frame order (ARCH1 3.9, 4). engine/frame-graph.js runs encode() for each in this order, then
// encodeLate() for each. Later beads replace one pass file each and never edit this list (ARCH1 8).
import {createPass as cull} from './cull.js';
import {createPass as shadows} from './shadows.js';
import {createPass as sky} from './sky.js';
import {createPass as fog} from './fog.js';
import {createPass as clusters} from './clusters.js';
import {createPass as opaque} from './opaque.js';
import {createPass as water} from './water.js';
import {createPass as foliage} from './foliage.js';
import {createPass as crowns} from './crowns.js';
import {createPass as transit} from './transit.js';
import {createPass as ao} from './ao.js';
import {createPass as highlight} from './highlight.js';
import {createPass as post} from './post.js';

export const PASSES = Object.freeze([
  {name: 'cull', createPass: cull},
  {name: 'shadows', createPass: shadows},
  {name: 'sky', createPass: sky},
  {name: 'fog', createPass: fog},
  {name: 'clusters', createPass: clusters},
  {name: 'opaque', createPass: opaque},
  {name: 'water', createPass: water},
  {name: 'foliage', createPass: foliage},
  {name: 'crowns', createPass: crowns},
  {name: 'transit', createPass: transit},
  {name: 'ao', createPass: ao},
  {name: 'highlight', createPass: highlight},
  {name: 'post', createPass: post},
].map(Object.freeze));

export const PASS_ORDER = Object.freeze(PASSES.map((p) => p.name));

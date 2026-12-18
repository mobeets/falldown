// ======================
// Ball class
// ======================
class Ball {
  constructor(x, y, r) {
    this.x = x;
    this.y = y;
    this.xprev = x;
    this.yprev = y;
    this.r = r;
    this.vx = 0;
    this.vy = 0;
  }

  update() {
    // save previous position
    this.xprev = this.x;
    this.yprev = this.y;
    this.vy += gravity;
    this.x += this.vx;
    this.y += this.vy;
    
    // Slow horizontal motion (friction)
    this.vx *= E.params.friction;

    // Keep inside screen
    if (this.x - levelStartX < this.r) { this.x = levelStartX + this.r; this.vx = 0; }
    if (this.x - levelStartX > levelWidth - this.r) { this.x = levelStartX + levelWidth - this.r; this.vx = 0; }
  }

  render() {
    fill(255, 200, 0);
    noStroke();
    circle(this.x, this.y - cameraY, this.r * 2);
  }
}

// ======================
// RectSegment class
// ======================
class RectSegment {
  constructor(index, x, y, w, h, color) {
    this.index = index;
    this.x = x;
    this.y = y;
    this.w = w;
    this.h = h;
    this.color = color;
  }

  update() {
  }

  render() {
    fill(this.color);
    rect(this.x, this.y - cameraY, this.w, this.h);
  }

  collidesWith(ball) {
    return resolvePlatformMotion(ball, [this]);
  }
}

// Return the earliest time (0..1) at which a moving circle touches this slab.
// Its center can meet a flat face or the radius-sized arc around a corner.
function sweptContact(x, y, dx, dy, r, slab) {
  const left = slab.x, right = left + slab.w;
  const top = slab.y, bottom = top + slab.h;
  if (Math.max(x, x + dx) + r < left || Math.min(x, x + dx) - r > right ||
      Math.max(y, y + dy) + r < top || Math.min(y, y + dy) - r > bottom) return null;

  const qx = Math.max(left, Math.min(x, right));
  const qy = Math.max(top, Math.min(y, bottom));
  const distance = Math.hypot(x - qx, y - qy);
  if (distance < r - 1e-8) {
    if (distance > 0) {
      return {t: 0, nx: (x-qx)/distance, ny: (y-qy)/distance, depth: r-distance};
    }
    // A spawn inside a slab needs the shortest exit, even at zero speed.
    const exits = [
      {nx:-1, ny:0, depth:x-left+r}, {nx:1, ny:0, depth:right-x+r},
      {nx:0, ny:-1, depth:y-top+r}, {nx:0, ny:1, depth:bottom-y+r}
    ];
    return {t:0, ...exits.reduce((a,b) => a.depth <= b.depth ? a : b)};
  }

  let best = null;
  function candidate(t, nx, ny) {
    if (t >= -1e-10 && t <= 1 && dx*nx + dy*ny < -1e-10 &&
        (!best || t < best.t)) best = {t: Math.max(0,t), nx, ny, depth:0};
  }
  if (dy !== 0) {
    const normal = dy > 0 ? -1 : 1;
    const t = ((dy > 0 ? top-r : bottom+r) - y) / dy;
    const atX = x + t*dx;
    if (atX >= left && atX <= right) candidate(t, 0, normal);
  }
  if (dx !== 0) {
    const normal = dx > 0 ? -1 : 1;
    const t = ((dx > 0 ? left-r : right+r) - x) / dx;
    const atY = y + t*dy;
    if (atY >= top && atY <= bottom) candidate(t, normal, 0);
  }
  const speed2 = dx*dx + dy*dy;
  if (speed2 === 0) return best;
  for (const sx of [-1,1]) {
    for (const sy of [-1,1]) {
      const ox = x - (sx < 0 ? left : right);
      const oy = y - (sy < 0 ? top : bottom);
      const dot = ox*dx + oy*dy;
      const disc = dot*dot - speed2*(ox*ox + oy*oy - r*r);
      if (disc < 0) continue;
      const t = (-dot - Math.sqrt(disc)) / speed2;
      const nx = (ox + t*dx)/r, ny = (oy + t*dy)/r;
      if (nx*sx >= 0 && ny*sy >= 0) candidate(t,nx,ny);
    }
  }
  return best;
}

function resolvePlatformMotion(ball, slabs, bounds) {
  let x = ball.xprev, y = ball.yprev;
  let dx = ball.x-x, dy = ball.y-y;
  let touched = false;
  // At the contact limit, discard residual motion rather than pass through a wall.
  for (let i = 0; i < 12; i++) {
    let first = null, owner;
    for (const slab of slabs) {
      const hit = sweptContact(x,y,dx,dy,ball.r,slab);
      if (hit && (!first || hit.t < first.t)) {
        first = hit;
        owner = slab.level;
      }
    }
    // A hole bordering the playfield can send a rebound into the screen edge.
    if (bounds && dx !== 0) {
      const nx = dx > 0 ? -1 : 1;
      const edge = dx > 0 ? bounds.right-ball.r : bounds.left+ball.r;
      const t = (edge-x)/dx;
      if (t >= 0 && t <= 1 && (!first || t < first.t)) {
        first = {t, nx, ny:0, depth:0, screenEdge:true};
        owner = null;
      }
    }
    if (!first) {
      x += dx;
      y += dy;
      break;
    }
    touched = true;
    if (owner && !owner.ballTouched) {
      owner.ballTouched = true;
      owner.timeBallFirstTouched = performance.now();
    }
    const {t,nx,ny,depth} = first;
    x += dx*t + nx*(depth+1e-8);
    y += dy*t + ny*(depth+1e-8);
    dx *= 1-t;
    dy *= 1-t;
    // Reflect vertical hole walls. Land/slide on floors and rounded lips.
    const gain = ny === 0 && !first.screenEdge ? 2 : 1;
    const inward = Math.min(0,dx*nx + dy*ny);
    dx -= gain*inward*nx;
    dy -= gain*inward*ny;
    const velocityIn = Math.min(0,ball.vx*nx + ball.vy*ny);
    ball.vx -= gain*velocityIn*nx;
    ball.vy -= gain*velocityIn*ny;
  }
  ball.x = x;
  ball.y = y;
  return touched;
}

// ======================
// Level class
// ======================
class Level {
  constructor(index, nSegments, width, height, trial, x, y, modeIndex, color, isModeSwitch, isVisible) {
    this.index = index;
    this.nSegments = nSegments;
    this.width = width;
    this.height = height;
    this.trial = trial;
    this.hole_locations = this.trial.hole_locations;
    this.x = x;
    this.y = y;
    this.isVisible = isVisible;
    this.holeUsed = -1;
    this.ballTouched = false;
    this.modeIndex = modeIndex;
    this.color = color;
    this.isModeSwitch = isModeSwitch;
    this.timeBallFirstTouched;
    
    this.segments = [];
    let segW = this.width / this.nSegments;

    this.segmentExists = [];
    for (let i = 0; i < this.nSegments; i++) {
      if (!this.hole_locations.includes(i)) {
        this.segmentExists.push(1);
        this.segments.push(new RectSegment(i, this.x + i * segW, y, segW, this.height, this.color));
      } else {
        this.segmentExists.push(0);
      }
    }
    // Adjacent solid segments share a top surface; only a hole exposes a wall.
    this.slabs = [];
    for (const seg of this.segments) {
      const last = this.slabs[this.slabs.length - 1];
      if (last && this.segmentExists[seg.index - 1]) {
        last.w = seg.x + seg.w - last.x;
      } else {
        this.slabs.push({x:seg.x, y, w:seg.w, h:height, level:this});
      }
    }
  }

  update() {
    for (let seg of this.segments) {
      seg.update();
    }
  }

  render() {
    if (this.isVisible) {
      for (let seg of this.segments) {
        seg.render();
      }
    }
  }

  collidesWith(ball) {
    return resolvePlatformMotion(ball, this.slabs);
  }
  
  passedThrough(ball) {
    if (this.holeUsed > -1) return false;
    if (!this.hole_locations.length) return false;
    
    // Check if the ball has crossed the level vertically
    if (ball.y - 2*ball.r > this.y + this.height) {

      // Compute horizontal grid index of the ball
      let segWidth = this.width / this.nSegments;

      // Compute which segment the ball was just in based on its previous x position
      let ballSegment = floor((ball.xprev - this.x) / segWidth);

      // find nearest hole location to ballSegment
      this.holeUsed = this.hole_locations.reduce((nearest, hole) =>
        abs(hole - ballSegment) < abs(nearest - ballSegment) ? hole : nearest
      );
      return true;
    }
    return false;
  }
  
  toJSON() {
    return {
      index: this.index,
      levelY: this.y,
      modeIndex: this.modeIndex,
      isModeSwitch: this.isModeSwitch,
      holeUsed: this.holeUsed,
      ballTouched: this.ballTouched,
      timeBallFirstTouched: this.timeBallFirstTouched
    };
  }
}

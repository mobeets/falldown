let levels = [];
let levelIndex = 0;
let cameraY = 0;
let cameraYTarget = 0;
let cameraMode; // options: 0 = 'follow', 1 = 'drift'
let nVisibleLevelsAhead = -1;

let gravity;
let ballAccel;      // acceleration added by pressing key
let modeSwitchRates;
let modeSwitchCooldown; // min levels per cameraMode
let levelWidth;     // total width in pixels
let levelHeight;   // vertical height of each level (i.e. vertical distance between platforms)
let levelStartX;    // x value where levels start (to center them)
let levelEndX;      // x value where levels end
let levelSpacing;   // vertical distance between levels
let scrollSpeed;     // speed at which camera drifts up in scroll mode
let initScrollSpeed; // initial scroll speed, used for calculating acceleration of scroll speed if applicable
let maxScrollSpeed;  // max scroll speed, used if scrollSpeed increases over time

let ball;
let experiment;
let trial_block;
let trial;
let config;
let photodiode;
let controls;
let user;
let clickSound;
let E;
let myFont;
let lastScore;

const PLAY_MODE = 0;
const PAUSE_MODE = 1;
const STARTING_MODE = 2;
const READY_MODE = 3;
const COMPLETE_MODE = 4;
const DRIFT_DEATH = 5;
let gameMode = READY_MODE;
let repeat_instructions = false;
let showRetryMessage = false;

// todo: track pause times

function preload() {
  clickSound = new Audio('static/click.mp3');
  myFont = loadFont('static/LuckiestGuy-Regular.ttf');
  config = loadConfig();
}

function setup() {
  let cnv = createCanvas(windowWidth, windowHeight);
  cnv.parent('canvas-container'); // attach to the centered div
  textFont(myFont);
  E = new Experiment(config);
  
  levelWidth = E.params.levelWidthProportion * windowWidth;
  levelHeight = E.params.levelHeight * (levelWidth / 600);
  levelStartX = (windowWidth - levelWidth) / 2;
  levelEndX = levelStartX + levelWidth;
  
  cameraMode = E.params.startCameraMode;

  photodiode = new Photodiode(E.params.photodiode, width, height);
  controls = new UnifiedControls(wsLogger);
  user = new TaskControls(controls);

  // adjust gravity and ballAccel relative to 600x600 window
  gravity = E.params.relativeGravity * (levelWidth / 600);
  ballAccel = E.params.relativeBallAccel * (levelWidth / 600);
  initScrollSpeed = E.params.scrollSpeed * (height / 600);
  maxScrollSpeed = E.params.maxScrollSpeed * (height / 600);
  deltaScrollSpeed = (maxScrollSpeed - initScrollSpeed) / (E.params.scrollSpeedSecsToMax * E.params.FPS);

  // set level spacing so that the same number of levels are visible
  levelSpacing = height / (E.params.nLevelsVisible);

  let gapSize = levelWidth / E.params.nSegments;
  ball = new Ball(levelWidth/2, 100, 0.1*gapSize);
  E.gameInfo = getGameInfo();
  newGame(false);
}

function newGame(restartGame = false, goBack = false, trialIndex = 0, gameOver = false) {
  levelIndex_disp = 0;
  repeat_instructions = false;
  showRetryMessage = false;
  levelPassedThrough_disp = -1;

  if (trial_block !== undefined) {
    lastScore = `${trial_block.trials.length} of ${trial_block.block_config.levels.length}`;
  }

  trial_block = E.next_block(restartGame, goBack);
  if (restartGame && !goBack && trialIndex > 0) {
    // restart current block at the specified trial
    // (subtract 10 here because when we restart, we create the first 10 levels)
    trial_block.trial_index = max(trialIndex-10, 0);
  }

  console.log("Current block config:", trial_block);
  if (trial_block === undefined) { gameMode = COMPLETE_MODE; return; }

  if(gameOver == true){gameMode = DRIFT_DEATH;} else{gameMode = READY_MODE;}

  // Set ball position
  const spawnDesign = trial_block.block_config.design;
  ball.x = spawnDesign && spawnDesign.spawn_segment !== undefined
    ? levelStartX + (spawnDesign.spawn_segment + 0.5) * levelWidth / E.params.nSegments
    : levelWidth/2;
  // Apply clearance to tutorials and legacy configurations as well.
  const occupiedColumns = new Set(trial_block.block_config.levels.flat());
  const segmentWidth = levelWidth / E.params.nSegments;
  const safeSpawns = Array.from({length: E.params.nSegments}, (_, i) => i)
    .filter(i => !occupiedColumns.has(i))
    .map(i => levelStartX + (i + 0.5) * segmentWidth);
  if (!safeSpawns.length) {
    // Legacy long blocks can collectively use every column. The spawn must
    // at least be over solid ground on the first platform.
    for (let i = 0; i < E.params.nSegments; i++) {
      if (!trial_block.block_config.levels[0].includes(i)) {
        safeSpawns.push(levelStartX + (i + 0.5) * segmentWidth);
      }
    }
  }
  if (!safeSpawns.length) throw new Error('No solid platform column available for spawning');
  const desiredSpawn = ball.x;
  ball.x = safeSpawns.reduce((a, b) => Math.abs(b - desiredSpawn) < Math.abs(a - desiredSpawn) ? b : a);
  if (trial_block.block_config.levels[0].some(h =>
      ball.x + ball.r > levelStartX + h * segmentWidth &&
      ball.x - ball.r < levelStartX + (h + 1) * segmentWidth)) {
    throw new Error('Unsafe spawn overlaps an entry hole');
  }
  ball.xprev = ball.x;
  const spawnY = Math.min(100, levelSpacing);
  ball.yprev = spawnY;
  trial_block.spawn = {x: ball.x, y: spawnY, time: performance.now()};
  trial_block.first_movement = null;
  wsLogger.log('block spawn', {block_index: trial_block.block_index,
    block_count: trial_block.block_count, spawn: trial_block.spawn,
    design: spawnDesign});
  ball.y = spawnY;
  ball.vx = 0;
  ball.vy = 0;
  cameraY = 0;
  cameraYTarget = 0;
  const blockParams = trial_block.block_config.params ?? {};
  cameraMode = blockParams.startCameraMode ?? 0;
  modeSwitchRates = blockParams.modeSwitchRates ?? [0, 0];
  modeSwitchCooldown = Math.max(0, (E.params.minLevelsPerMode ?? 0) - 1);

  scrollSpeed = initScrollSpeed;

  nVisibleLevelsAhead = blockParams.nVisibleLevelsAhead;
  if (nVisibleLevelsAhead === undefined) nVisibleLevelsAhead = -1;
  
  // Create initial levels
  levels = [];
  levelIndex = 0;
  let prevTrial;
  for (let i = 0; i < E.params.nLevelsVisible; i++) {
    trial = trial_block.next_trial();
    if (trial === undefined) continue;

    let y = (2 + i) * levelSpacing;
    levelIndex++;

    let isVisible = true;
    if (nVisibleLevelsAhead > -1) isVisible = levelIndex-1 <= nVisibleLevelsAhead;
    const previousLevel = levels[levels.length - 1];
    const modeInfo = previousLevel
      ? checkForModeSwitch(previousLevel.modeIndex)
      : {modeIndex: cameraMode, doModeSwitch: false};

    levels.push(new Level(
      levelIndex, E.params.nSegments, levelWidth, levelHeight, trial,
      levelStartX, y, modeInfo.modeIndex,
      E.params.modeRectColors[modeInfo.modeIndex], modeInfo.doModeSwitch, isVisible
    ));
    prevTrial = trial;
  }
}

function checkForModeSwitch(modeIndex) {
  if (modeSwitchCooldown > 0) {
    modeSwitchCooldown--;
  } else if (random() < modeSwitchRates[modeIndex]) {
    modeSwitchCooldown = Math.max(0, (E.params.minLevelsPerMode ?? 0) - 1);
    return {modeIndex: 1 - modeIndex, doModeSwitch: true};
  }
  return {modeIndex, doModeSwitch: false};
}

function decisionEvent(level) {
  let event = level.toJSON();
  event.cameraMode = cameraMode;
  event.ballX = ball.x;
  event.ballY = ball.y;
  event.cameraY = cameraY;
  event.scrollSpeed = scrollSpeed;
  return event;
}

function draw() {
  frameRate(E.params.FPS);
  background(40);
  fill(0); noStroke(); rect(0, 0, levelStartX, height);
  fill(0); noStroke(); rect(levelEndX, 0, windowWidth - levelEndX, height);

  controls.update();
  checkUserButtonPresses();

  if (gameMode == PLAY_MODE) {
    const movementSpeed = E.params.maxBallAccelScale * ballAccel;

    if (user.moveLeft) {
      if (E.params.isMomentum === true || E.params.isMomentum === undefined) {
        ball.vx -= ballAccel;
      } else {
        ball.vx = -movementSpeed;
      }
      trial_block.log_user_input(-1);
    } else if (user.moveRight) {
      if (E.params.isMomentum === true || E.params.isMomentum === undefined) {
        ball.vx += ballAccel;
      } else {
        ball.vx = movementSpeed;
      }
      trial_block.log_user_input(1);
    } else {
      if (!E.params.isMomentum) {
        ball.vx = 0;
      }
    }

    ball.vx = constrain(ball.vx, -movementSpeed, movementSpeed);
    trial_block.log_states(ball); // logs ball and camera states
    ball.update();
    if (trial_block.first_movement === null && ball.x !== ball.xprev) {
      trial_block.first_movement = {time: performance.now(), x: ball.x,
        direction: ball.x > ball.xprev ? 'right' : 'left'};
      wsLogger.log('first horizontal movement', {
        block_index: trial_block.block_index, block_count: trial_block.block_count,
        movement: trial_block.first_movement});
    }

    // Set y offset based on camera mode
    /*
    if (cameraMode === 0) {
      // keep ball halfway up screen, but smooth movements
      cameraY = 0.25*(ball.y - height/2) + 0.75*cameraY;
      cameraYTarget = cameraY;
    

    } else if (cameraMode === 1) {
      // cameraY += scrollSpeed;      
      // if ball is in lower part of screen, keep camera fixed on ball so that ball can't go lower, but continue to update cameraYTarget so that when ball goes back up it will be back in the right place
      if (ball.y - cameraYTarget > 3*height/5) {
        cameraY = 0.1*(ball.y - 3*height/5) + 0.9*cameraY;
        cameraYTarget = cameraY;
      } else {
        cameraY = cameraYTarget;
      }      
      cameraYTarget += scrollSpeed;
    }
    */

    //NEW CODE
    /// LIMIT FUTURE VISION BY HAVING THE BALL REALLY LOW ON THE SCREEN
    let targetScreenY = (E.params && E.params.showFewerLevels) ? (height * 0.85) : (height / 2);
    let driftLimitY = (E.params && E.params.showFewerLevels) ? (height * 0.85) : (3 * height / 5);

    // if (E.block_index % 2 == 1 && E.block_index > 3) {
    //   cameraMode = 1
    // } else { cameraMode = 0 }

    if (cameraMode === 0) {

      cameraY = Math.max(0, 0.25 * (ball.y - targetScreenY) + 0.75 * cameraY);
      cameraYTarget = cameraY;
    } else if (cameraMode === 1) {
      
      // 1. Define the baseline constant drift for the top 3/4 of the screen.
      // (I included your level multiplier here so it still scales with the level index!)
      let baseSpeed = E.params.scrollSpeed + constrain(0.1 * levelIndex_disp * E.params.scrollSpeed, 0, E.params.scrollSpeed);

      // 2. Check where the ball is relative to the camera right now.
      let currentScreenY = ball.y - cameraY;

      // 3. Define the invisible threshold for the bottom quarter.
      let pushLine = height * 0.6; 

      let finalSpeed = baseSpeed;

      // 4. If the ball enters the bottom 25%, apply the smooth push.
      if (currentScreenY > pushLine) {
        
        // Calculate exactly how many pixels past the line the ball is.
        let excess = currentScreenY - pushLine;

        // Square the excess to create a smooth but highly aggressive speed curve.
        // e.g., 1px past the line = 1^2. 100px past the line = 10,000.
        let pushMultiplier = 0.001; // Tune this number!
        let extraSpeed = (excess * excess) * pushMultiplier;

        finalSpeed += extraSpeed;
      }

      // 5. Apply the final calculated speed.
      cameraY += finalSpeed;
      
      // Safety sync: Ensure cameraYTarget stays updated so transitioning back to mode 0 doesn't snap.
      cameraYTarget = cameraY;
    }
    /// END NEW CODE

    // Check for any block instructions
    let blockInstrs = trial_block.block_config.params?.instructions;
    if (blockInstrs !== undefined && blockInstrs.length > 0) {
      showInstructions(blockInstrs, 50);
    }
    
    // Add any new levels that will be visible
    const viewportBottomY = cameraY + height;
    while (levels.length > 0) {
      const lastLevel = levels[levels.length - 1];
      const newY = lastLevel.y + levelSpacing;
      if (newY > viewportBottomY) break;

      const trial = trial_block.next_trial();
      if (trial === undefined) break;

      const modeInfo = checkForModeSwitch(lastLevel.modeIndex);

      levels.push(new Level(
        ++levelIndex, E.params.nSegments, levelWidth, levelHeight, trial,
        levelStartX, newY, modeInfo.modeIndex,
        E.params.modeRectColors[modeInfo.modeIndex], modeInfo.doModeSwitch,
        nVisibleLevelsAhead === -1
      ));
    }

    resolvePlatformMotion(ball, levels.flatMap(level => level.slabs),
      {left: levelStartX, right: levelEndX});

    // Update and render levels
    let maxIndexOfCompletedLevels = -1;
    for (let lvl of levels) {
      lvl.update();

      if (lvl.passedThrough(ball)) {
        levelIndex_disp++;
        levelPassedThrough_disp = lvl.holeUsed;

        const levelNumber = lvl.trial.index + 1;
        const requiredHole = trial_block.block_config.params?.requiredHoles?.[levelNumber];
        if (requiredHole !== undefined && lvl.holeUsed !== requiredHole) {
          repeat_instructions = true;
        }

        // trial_block.add_trial(lvl);
        lvl.trial.trigger(decisionEvent(lvl));

        trial_block.last_trial_completed = lvl.trial.index+1;
        markEvent(); // trigger photodiode and play sound
        // toggle mode when we pass through
        if (lvl.isModeSwitch) cameraMode = lvl.modeIndex; //int(!cameraMode);
      }

      if (lvl.holeUsed > -1) {
        maxIndexOfCompletedLevels = Math.max(maxIndexOfCompletedLevels, lvl.index);
      }
      if (nVisibleLevelsAhead === -1 ||
          lvl.index <= maxIndexOfCompletedLevels + nVisibleLevelsAhead + 1) {
        lvl.isVisible = true;
      }
      lvl.render();
    }
  
    // Remove all levels that went off top and add new ones at bottom
    while (levels.length > 0 && levels[0].y + levels[0].height - cameraY < -50) {
      levels.shift();
    }

    if (trial_block.is_complete()) { // all levels have been completed
      if (!repeat_instructions){
        newGame(false);
      } else{
        newGame(true, false);
        showRetryMessage = true;
      }
    }

    // Render ball
    ball.render();
    
    // Game over condition
    if ((cameraMode === 1) && (ball.y - cameraY < 0)) {
      // this will restart current block at the same trial
      newGame(true, false, trial_block.trial_index, gameOver = true);
    }
    
    drawHUD();

  } else {
    drawPauseScreen();
  }
  
  // render photodiode last
  photodiode.update();
  photodiode.render();
}

function formatTime(seconds) {
  const m = Math.floor(seconds / 60).toString().padStart(2, '0');
  const s = Math.floor(seconds % 60).toString().padStart(2, '0');
  const tenth = Math.floor((seconds % 1) * 10);
  return `${m}:${s}.${tenth}`;
}

function drawTimer(elapsedTimeMsecs) {
  if (isNaN(elapsedTimeMsecs) || elapsedTimeMsecs === undefined) {
    return;
  }
  fill(255); 
  noStroke();
  textSize(20);
  textAlign(CENTER, CENTER);
  const cx = levelStartX / 2;
  const cy = 20;
  let timerText = formatTime(elapsedTimeMsecs / 1000);
  text(timerText, cx, cy);
  //text(levelIndex_disp, cx+100, cy);
  //text(levelPassedThrough_disp, cx+200, cy);
  //text(E.block_index, cx+300, cy);
  //text(int(repeat_instructions), cx+400, cy);
  //text(ballY, cx+500, cy);
  //text(targetScreenY, cx+600, cy);
  //text(cameraMode, cx+600, cy);
}

function drawCompletionWedge(pct) {
  const cx = levelStartX / 2;
  const cy = cx;
  const r = Math.floor(levelStartX / 4);

  const startAngle = -HALF_PI; // 12 o'clock
  const endAngle = -HALF_PI + TWO_PI * (pct / 100);

  // Green wedge
  fill(0, 200, 100);
  noStroke();
  arc(cx, cy, r * 2, r * 2, startAngle, endAngle, PIE);

  // White border (circle outline only)
  noFill();
  stroke(255);
  strokeWeight(3);
  ellipse(cx, cy, r * 2, r * 2);
}

function drawHUD() {
  if (trial_block === undefined) return;
  let elapsedTimeMsecs = trial_block.get_elapsed_time();
  drawTimer(elapsedTimeMsecs);

  let totalTrials = trial_block.block_config.levels.length;
  let currentTrial = trial_block.last_trial_completed;
  let progressPct = 0;
  if (totalTrials > 0) {
      progressPct = constrain(currentTrial / totalTrials, 0, 1);
  }
  drawCompletionWedge(progressPct * 100);
}


function showInstructions(text_lines, yOffset) {
  textSize(20);
  textFont('arial');
  fill('white');
  for (var i = 0; i < text_lines.length; i++) {
    // text wrapping seems to ignore centering
    // so to get a width/2 text box centered in screen
    //  we constrain width to width/2, and start text at width/4
    text(text_lines[i], width / 4, yOffset + 35*i, width / 2);
  }
  textFont(myFont);
}

function drawPauseScreen() {
  textAlign(CENTER, CENTER);
  // fill(color(50, 50, 50, 200));
  // rect(0, 0, width, height);
  fill('white');
  textSize(48);

  let firstLineY = 2 * height / 9;
  let secondLineY = 3 * height / 9;
  let thirdLineY = 4 * height / 9;
  
  let controlInstruction = "Use the left joystick";
  let nextButton = "START";
  if (E.params.isCloudStudy) {
    controlInstruction = "Press the left and right arrow keys";
    nextButton = "spacebar";
  }
  let gameInstrStr = "In this task you will attempt to move a ball through different mazes as quickly as possible.";
  let nextInstrStr = "Press " + nextButton + " to continue.";
  let welcomeInstrStrs = [gameInstrStr, controlInstruction + " to move the ball.", nextInstrStr];
  let pauseInstStrs = [nextInstrStr];

  if (gameMode == PAUSE_MODE) {
    text("PAUSED", width / 2, firstLineY);
    
    showInstructions(pauseInstStrs, thirdLineY);
  } else if (gameMode == STARTING_MODE) {
    text("GAME COMPLETE", width / 2, firstLineY);

    textSize(32);
    text("Game " + (E.block_index+1).toFixed(0) + " of " + Object.keys(E.block_configs).length.toFixed(0), width / 2, secondLineY + 0);
  } else if(gameMode == DRIFT_DEATH){
    text("Oops!", width / 2, firstLineY);
    textSize(24);
    text("Try not to get caught by the drift!", width / 2, (secondLineY+firstLineY)/2);
    text("Press " + nextButton + " to pick up where you left off!", width/2, secondLineY);
  } else if (gameMode == READY_MODE) {
    if (trial_block.block_count === 0) {
      text("Welcome!", width / 2, firstLineY);
      showInstructions(welcomeInstrStrs, secondLineY);
    } else {
      if (showRetryMessage){
        text("Try Again", width / 2, firstLineY);
        textSize(24);
        text("Find The Shortest Possible Path", width / 2, (secondLineY+firstLineY)/2);
      } else {
        text("Great job!", width / 2, firstLineY);
      }
      
      textSize(32);
      text("Game " + (E.block_index+1).toFixed(0) + " of " + Object.keys(E.block_configs).length.toFixed(0), width / 2, secondLineY + int(showRetryMessage)*15);

      // Check for any pre-block instructions
      let blockInstrs = trial_block.block_config.params?.pre_instructions;
      if (!blockInstrs) {
        blockInstrs = [];
      }
      showInstructions(blockInstrs.concat(pauseInstStrs), thirdLineY);
    }
    textSize(32);
  } else if (gameMode == COMPLETE_MODE) {
    text("EXPERIMENT COMPLETE", width / 2, firstLineY);
    textSize(32);
    text("Thank you!", width / 2, secondLineY + 0);
    redirectAtStudyCompletion(E.params.redirectUrl);
    
  } else {
    console.log("Invalid gameMode");
  }

  if (gameMode != COMPLETE_MODE) {
    if (E.params.debug) {
      text("'N' for next game", width / 2, secondLineY + 80);
      text("'R' to restart current game", width / 2, secondLineY + 120);
      text("'S' to save game data", width / 2, secondLineY + 160);
    }
  }
}

function redirectAtStudyCompletion(url) {
  if (!url) { return; }
  setTimeout(() => {
    window.location.href = url;
  }, 1000); // redirect in 1000ms = 1 second
}

function checkUserButtonPresses() {
  let eventMsg;
  if (gameMode == PLAY_MODE) {
    if (user.pause) {
      // pause game
      eventMsg = 'pause';
      gameMode = PAUSE_MODE;
      // save experiment to json
      wsLogger.saveJson(E);
      if (trial_block !== undefined) trial_block.log_pause_start();
    }
  } else if (user.pause && gameMode != COMPLETE_MODE) {
    // unpause game
    eventMsg = 'unpause';
    gameMode = PLAY_MODE;
    if (trial_block !== undefined) {
      trial_block.log_pause_end();
    }
  } else if(user.pause && gameMode == DRIFT_DEATH){
    eventMsg = 'resurrect';
    gameMode = PLAY_MODE;
    if (trial_block !== undefined) {
      trial_block.log_pause_end();
    }
  }
  else if (!E.params.isCloudStudy) {
    // the following are unavailable controls in a cloud study
    if (user.next_block && gameMode != COMPLETE_MODE) {
      // go to the next block
      eventMsg = 'new game (going to next block)';
      newGame(false);
    } else if (user.back_block && gameMode != COMPLETE_MODE) {
      // go back a block
      eventMsg = 'new game (going back a block)';
      newGame(false, true);
    } else if (user.restart_block) {
      eventMsg = 'restart block';
      newGame(true);
    }
  } else if (user.save) {
    wsLogger.saveJson(E);
  }
  if (eventMsg !== undefined) {
    wsLogger.log("interaction", {eventMsg});
  }
  //if (user.pause && gameMode == READY_MODE){repeat_instructions = false;}
}

// for discrete events that we want to timestamp
function markEvent() {
  if (!E.params.isCloudStudy) {
    photodiode.trigger(50);
    clickSound.play();
  }
}

// hook up to universal controls
function keyPressed(event) { controls.keyPressed(event); }
function keyReleased(event) { controls.keyReleased(event); }
function mousePressed(event) { controls.mousePressed(event); }
function mouseReleased(event) { controls.mouseReleased(event); }

function getGameInfo() {
  return {
    width: width,
    height: height,
    levelWidth: levelWidth,
    levelHeight: levelHeight,
    levelStartX: levelStartX,
    levelEndX: levelEndX,
    ballRadius: ball.r,
    ballAccel: ballAccel,
    gravity: gravity,
    initScrollSpeed: initScrollSpeed,
    maxScrollSpeed: maxScrollSpeed,
    levelSpacing: levelSpacing,
  };
}


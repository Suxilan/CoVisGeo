const $ = (selector) => document.querySelector(selector);
const menu = $(".menu");
menu.onclick = () =>
  menu.setAttribute("aria-expanded", menu.getAttribute("aria-expanded") !== "true");
$("nav").addEventListener("click", (e) => {
  if (e.target.closest("a")) menu.setAttribute("aria-expanded", false);
});
for (const button of document.querySelectorAll("[data-panel]")) {
  button.onclick = () => {
    for (const tab of button.closest(".choices").children) {
      tab.setAttribute("aria-pressed", tab === button);
      document.getElementById(tab.dataset.panel).hidden = tab !== button;
    }
  };
}
for (const button of document.querySelectorAll(".copy")) {
  button.onclick = async () => {
    const block = button.parentElement.querySelector("pre:not([hidden])");
    try {
      await navigator.clipboard.writeText(block.textContent);
      button.textContent = "Copied";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(block);
      getSelection().removeAllRanges();
      getSelection().addRange(range);
      button.textContent = "Select and copy";
    }
    setTimeout(() => (button.textContent = "Copy"), 1800);
  };
}

async function asset(name) {
  const response = await fetch("assets/" + name);
  if (!response.ok) throw Error("Could not load " + name);
  return response;
}
const stage = $(".stage");
const samples = [14, 34, 36, 45];
const colors = ["#B7A2FF", "#9CBFFF", "#86DDFA", "#6FF0D2"];
let pinned = -1,
  selected = -1,
  detail,
  cloud;
const { views, ground } = await (await asset("views.json")).json();
const diagram = asset("method.svg")
  .then((response) => response.text())
  .then((svg) => {
    $("#diagram").innerHTML = svg;
    highlight(selected);
  });
const packed = asset("cloud.bin")
  .then((response) => response.arrayBuffer())
  .then(decode);
function decode(buffer) {
  const bytes = new DataView(buffer);
  const count = bytes.byteLength / 9;
  const data = new Float32Array(count * 6);
  for (let i = 0; i < count; i++) {
    for (let axis = 0; axis < 3; axis++) {
      data[i * 6 + axis] = bytes.getInt16(i * 9 + axis * 2, true) / 3100;
      data[i * 6 + axis + 3] = bytes.getUint8(i * 9 + 6 + axis) / 255;
    }
  }
  return data;
}
function cameraOverlay(canvas) {
  const layer = document.createElement("canvas");
  layer.className = "poses";
  layer.width = canvas.width;
  layer.height = canvas.height;
  layer.setAttribute("aria-hidden", "true");
  canvas.after(layer);
  const ctx = layer.getContext("2d");
  const size = canvas.id === "cloud" ? 1.35 : 1;
  return function paint(orientation, frame, close) {
    const [cos, sin, pitchCos, pitchSin] = orientation;
    const [width, height, centerX, centerY] = frame;
    function screen([x, y, z]) {
      const u = cos * x + sin * z;
      const v = pitchCos * y - pitchSin * (cos * z - sin * x);
      return [
        ((1 + (u - centerX) / width) * layer.width) / 2,
        ((1 - (v - centerY) / height) * layer.height) / 2,
      ];
    }
    function frustum(camera, color, thickness) {
      const origin = screen(camera.position);
      const corners = camera.corners.map(screen);
      ctx.strokeStyle = color;
      ctx.lineWidth = thickness * size;
      ctx.beginPath();
      for (const [index, corner] of corners.entries()) {
        ctx.moveTo(...origin);
        ctx.lineTo(...corner);
        ctx.lineTo(...corners[(index + 1) % 4]);
      }
      ctx.stroke();
    }
    ctx.clearRect(0, 0, layer.width, layer.height);
    for (const [index, camera] of views.entries()) {
      const row = samples.indexOf(index + 1);
      const highlight = row >= 0 && (selected < 0 || row === selected);
      frustum(camera, highlight ? colors[row] : "#80bafa99", highlight ? 2.4 : 1.2);
      if (row >= 0 && row === selected) {
        ctx.beginPath();
        ctx.arc(...screen(camera.position), 21 * size, 0, 2 * Math.PI);
        ctx.stroke();
      }
    }

    const origin = screen(ground.position);
    ctx.beginPath();
    for (const target of ground.targets) {
      ctx.moveTo(...origin);
      ctx.lineTo(...screen(target));
    }
    ctx.strokeStyle = close ? "#ffb06696" : "#ffb06680";
    ctx.lineWidth = size * (close ? 1.6 : 1.15);
    ctx.stroke();
    frustum(ground, "#ff995d", 2.4);
    ctx.fillStyle = "#ff9e66";
    ctx.strokeStyle = "#091226";
    ctx.lineWidth = 3 * size;
    ctx.beginPath();
    ctx.arc(...origin, 9 * size, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
    const left = origin[0] < layer.width / 2;
    const offset = left ? -1 : 1;
    const end = origin[0] + offset * 72 * size;
    const level = origin[1] + (origin[1] > 0.86 * layer.height ? -68 : 62) * size;
    ctx.beginPath();
    ctx.moveTo(...origin);
    ctx.lineTo(end, level);
    ctx.lineTo(end + offset * 38, level);
    ctx.strokeStyle = "#ffb587";
    ctx.lineWidth = 2 * size;
    ctx.stroke();
    ctx.font = "600 " + Math.round(26 * size) + 'px "Public Sans", sans-serif';
    ctx.textAlign = left ? "right" : "left";
    ctx.textBaseline = "middle";
    const labelX = end + offset * 52;
    ctx.strokeStyle = "#081122";
    ctx.lineWidth = 7;
    ctx.strokeText("Ground", labelX, level);
    ctx.fillStyle = "#ffb587";
    ctx.fillText("Ground", labelX, level);
  };
}

function renderer(canvas, data, stop) {
  const gl = canvas.getContext("webgl", { alpha: true, antialias: true });
  if (!gl) throw Error("WebGL unavailable");
  const program = gl.createProgram();
  function attach(type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS))
      throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program, shader);
  }
  attach(
    gl.VERTEX_SHADER,
    `
    attribute vec3 position, color;
    uniform vec4 orientation, frame;
    uniform float radius;
    varying vec3 rgb;
    void main() {
      vec2 rotated = vec2(dot(orientation.xy, position.xz),
                          dot(vec2(-orientation.y, orientation.x), position.xz));
      float v = orientation.z * position.y - orientation.w * rotated.y;
      float depth = dot(orientation.wz, vec2(position.y, rotated.y));
      gl_Position = vec4((vec2(rotated.x, v) - frame.zw) / frame.xy, -depth / 17., 1.);
      gl_PointSize = radius;
      rgb = color;
    }
  `,
  );
  attach(
    gl.FRAGMENT_SHADER,
    `
    precision mediump float;
    varying vec3 rgb;
    void main() {
      vec2 delta = gl_PointCoord - 0.5;
      if(dot(delta,delta) > 0.27) discard;
      gl_FragColor = vec4(rgb,1.);
    }
  `,
  );
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS))
    throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  for (const [name, offset] of [
    ["position", 0],
    ["color", 3],
  ]) {
    const attribute = gl.getAttribLocation(program, name);
    gl.enableVertexAttribArray(attribute);
    gl.vertexAttribPointer(attribute, 3, gl.FLOAT, false, 24, offset * 4);
  }
  gl.enable(gl.DEPTH_TEST);
  gl.depthFunc(gl.LEQUAL);
  const rotation = gl.getUniformLocation(program, "orientation");
  const bounds = gl.getUniformLocation(program, "frame");
  const pixels = gl.getUniformLocation(program, "radius");
  const paint = cameraOverlay(canvas);
  const mobile = matchMedia("(max-width: 740px)");
  let close = false;
  let phi = -0.65,
    theta = 0.51,
    drag = null;
  function draw(moving = false) {
    const orientation = [Math.cos(phi), Math.sin(phi), Math.cos(theta), Math.sin(theta)];
    const width = close ? 2.64 : 7.05;
    const height = (width * canvas.height) / canvas.width;
    const centerX = close ? 0.3 * orientation[0] + 1.15 * orientation[1] : 0;
    const centerY = close
      ? 0.14 * orientation[2] - (1.15 * orientation[0] - 0.3 * orientation[1]) * orientation[3]
      : 2.08;
    const frame = [width, height, centerX, centerY];
    const reduced = moving || (mobile.matches && !close);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniform4fv(rotation, orientation);
    gl.uniform4fv(bounds, frame);
    gl.uniform1f(pixels, close ? 4.2 : reduced ? 3.6 : 2.65);
    gl.drawArrays(gl.POINTS, 0, Math.floor(data.length / (reduced ? 18 : 6)));
    paint(orientation, frame, close);
  }
  function focus(value) {
    stop();
    close = value;
    phi = close ? -0.95 : -0.65;
    theta = close ? 0.42 : 0.51;
    if (canvas.id === "campus") {
      $("#focus").textContent = close ? "Overview" : "Ground detail";
      $("#focus").setAttribute("aria-pressed", close);
    }
    draw();
  }
  function reset() {
    focus(false);
  }
  function move(horizontal, vertical, moving = false) {
    phi += horizontal;
    theta = Math.max(0.12, Math.min(1.4, theta + vertical));
    draw(moving);
  }
  canvas.onpointerdown = (e) => {
    stop();
    drag = [e.clientX, e.clientY];
    canvas.setPointerCapture(e.pointerId);
  };
  canvas.onpointermove = (e) => {
    if (!drag) return;
    move((e.clientX - drag[0]) * 0.009, (e.clientY - drag[1]) * 0.006, true);
    drag = [e.clientX, e.clientY];
  };
  canvas.onlostpointercapture = () => {
    drag = null;
    draw();
  };
  canvas.ondblclick = reset;
  canvas.onkeydown = (e) => {
    if (!e.key.startsWith("Arrow")) return;
    e.preventDefault();
    stop();
    move(
      e.key === "ArrowLeft" ? -0.13 : e.key === "ArrowRight" ? 0.13 : 0,
      e.key === "ArrowUp" ? 0.07 : e.key === "ArrowDown" ? -0.07 : 0,
    );
  };
  canvas.addEventListener("webglcontextlost", () => {
    stop();
    canvas.classList.remove("ready");
    if (canvas.id === "cloud") mode(false);
  });
  draw();
  canvas.classList.add("ready");
  return { draw, move, reset, focus };
}
const play = $("#play");
let playing = false,
  visible = false,
  last = 0,
  frame;
function animate(time) {
  if (time - last >= 40) {
    cloud.move(Math.min(time - last, 80) * 0.00009, 0, true);
    last = time;
  }
  frame = requestAnimationFrame(animate);
}
function playback(value) {
  playing = value;
  if (!playing && visible) cloud.draw();
  play.textContent = playing ? "Pause" : "Rotate";
  cancelAnimationFrame(frame);
  if (visible && playing) frame = requestAnimationFrame(animate);
}
packed
  .then((data) => {
    cloud = renderer($("#campus"), data, () => playback(false));
    $("#scene-state").textContent = "Drag to rotate";
    play.hidden = $("#reset").hidden = $("#focus").hidden = false;
    $("#focus").onclick = () =>
      cloud.focus($("#focus").getAttribute("aria-pressed") !== "true");
    play.onclick = () => playback(!playing);
    $("#reset").onclick = cloud.reset;
    new IntersectionObserver((entries) => {
      visible = entries[0].isIntersecting;
      playback(playing);
      if (visible) cloud.draw();
    }).observe($("#campus"));
    playback(!matchMedia("(prefers-reduced-motion: reduce)").matches);
  })
  .catch(() => ($("#scene-state").textContent = "Static reconstruction"));
function highlight(index) {
  selected = index;
  samples.forEach((rank, i) => {
    for (const node of document.querySelectorAll(".d" + (i + 1) + ",#rank" + rank)) {
      node.classList.toggle("fade", index >= 0 && index !== i);
      node.classList.toggle("bright", index === i);
    }
    for (const target of document.querySelectorAll('[data-rank="' + rank + '"]')) {
      target.setAttribute("aria-pressed", pinned === i);
    }
  });
  $("#active").textContent =
    index < 0 ? "" : "Camera " + views[samples[index] - 1].id + " / Rank " + samples[index];
  detail?.draw();
}
const toggle = $("#switch");
async function mode(value) {
  if (value && !detail) {
    try {
      const data = await packed;
      detail ??= renderer($("#cloud"), data, () => {});
    } catch {
      toggle.textContent = "WebGL unavailable";
      toggle.disabled = true;
      return;
    }
  }
  stage.classList.toggle("live", value);
  toggle.textContent = value ? "Static view" : "Explore in 3D";
  toggle.setAttribute("aria-pressed", value);
  $("#cloud").tabIndex = value ? 0 : -1;
  detail?.draw();
}
toggle.onclick = () => mode(!stage.classList.contains("live"));
$("#cloud").onclick = () => {
  if (!stage.classList.contains("live")) mode(true);
};
samples.forEach((rank, i) => {
  const view = views[rank - 1];
  for (const inline of [true, false]) {
    const button = document.createElement("button");
    button.dataset.rank = rank;
    button.setAttribute("aria-label", "Locate camera " + view.id + " at rank " + rank);
    if (inline) {
      button.className = "hit";
      button.style.top = ((185 + 116 * i) / 928) * 100 + "%";
      stage.append(button);
    } else {
      button.innerHTML =
        '<img alt="" src="assets/view-' +
        (i + 1) +
        '.webp"><span>Rank ' +
        rank +
        "<small>Bridge " +
        view.score.toFixed(3) +
        "</small></span>";
      $(".samples").append(button);
    }
    button.onpointerenter = button.onfocus = () => highlight(i);
    button.onpointerleave = button.onblur = () => highlight(pinned);
    button.onclick = () => {
      pinned = pinned === i ? -1 : i;
      highlight(pinned);
      if (pinned >= 0) {
        mode(true);
        if (!inline) stage.parentElement.scrollTo({ left: 0 });
      }
    };
  }
});
const track = $("#track"),
  tip = $("output");
track.onpointermove = (e) => {
  const rect = track.getBoundingClientRect();
  const rank = Math.min(
    54,
    Math.max(1, Math.floor(((e.clientY - rect.top) * 54) / rect.height) + 1),
  );
  const pos = stage.getBoundingClientRect();
  tip.style.left = rect.left - pos.left - 8 + "px";
  tip.style.top = e.clientY - pos.top + "px";
  tip.textContent = "Rank " + rank + " / " + views[rank - 1].score.toFixed(5);
  tip.hidden = false;
  const row = samples.indexOf(rank);
  highlight(row < 0 ? pinned : row);
};
track.onpointerleave = () => {
  tip.hidden = true;
  highlight(pinned);
};
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    menu.setAttribute("aria-expanded", false);
    pinned = -1;
    highlight(-1);
    mode(false);
  }
});
mode(false);
await diagram;

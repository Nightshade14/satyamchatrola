import { DoubleSide, GLSL3, ShaderMaterial, Vector2, Vector3, type Texture } from 'three';

/**
 * The engraving look. Every surface is filled with ink and ruled with cream lines, like the picture on a banknote:
 * more light means thicker lines. The lines lie on the object, but their spacing follows the screen, so they stay
 * fine from any distance. A second pass adds the outlines.
 */
export const light = new Vector3(0.5, 0.75, 0.35).normalize();
const shared = { uLight: { value: light }, uDraw: { value: 1 }, uFog: { value: new Vector2(600, 1200) }, uPitch: { value: 7 } };
export const look = shared;

const INK = 'vec3(0.1216, 0.2431, 0.5804)', DEEP = 'vec3(0.066, 0.145, 0.395)', CREAM = 'vec3(0.953, 0.933, 0.890)', LINE = 'vec3(0.72, 0.775, 0.925)';

export const engraved = (rise = 0) => new ShaderMaterial({
  glslVersion: GLSL3,
  side: DoubleSide,
  uniforms: { ...shared, uRise: { value: rise } },
  vertexShader: `
    in float aLit; in float aId;
    uniform float uRise;
    out vec3 vAt; out vec3 vN; out float vLit; flat out float vId; out float vFar;
    void main() {
      vec4 at = instanceMatrix * vec4(position, 1.0);
      at.y += uRise * aLit * (position.y + 0.5);
      vAt = at.xyz;
      vN = mat3(modelMatrix) * (mat3(instanceMatrix) * normal);
      vLit = aLit; vId = aId;
      vec4 eye = viewMatrix * modelMatrix * at;
      vFar = -eye.z;
      // From far away the cores are too small for outlines of their own.
      if (uRise > 0.0 && vFar > 70.0 + 150.0 * fract(aId * 57.0)) vId = 0.5;
      gl_Position = projectionMatrix * eye;
    }`,
  fragmentShader: `
    precision highp float;
    layout(location = 0) out vec4 oColor;
    layout(location = 1) out vec4 oShape;
    uniform vec3 uLight; uniform float uDraw; uniform vec2 uFog; uniform float uPitch;
    in vec3 vAt; in vec3 vN; in float vLit; flat in float vId; in float vFar;
    float rule(float c, float gap, float tone, float px) {
      float d = abs(fract(c / gap - 0.5) - 0.5) * gap;
      float w = tone * gap * 0.5;
      return (1.0 - smoothstep(w - px * 0.6, w + px * 0.6, d)) * smoothstep(0.0, 0.05, tone);
    }
    void main() {
      vec3 n = normalize(vN); if (!gl_FrontFacing) n = -n;
      vec3 a = abs(n);
      float c = a.y > max(a.x, a.z) ? (vAt.x + vAt.z) * 0.7071 : vAt.y;
      float px = max(length(vec2(dFdx(c), dFdy(c))), 1e-5);
      float level = log2(px * uPitch), gap = exp2(floor(level)), part = fract(level);
      float lit = max(dot(n, uLight), 0.0);
      float tone = 0.03 + 0.3 * lit * lit;
      float line = max(rule(c, gap * 2.0, tone * (0.5 + 0.5 * part), px), rule(c + gap, gap * 2.0, tone * (1.0 - part), px));
      vec3 color = mix(${DEEP}, ${INK}, 0.25 + 0.75 * smoothstep(0.0, 0.8, lit));
      color = mix(color, ${LINE}, line * 0.85);
      color = mix(color, ${CREAM} * (0.86 + 0.14 * smoothstep(0.1, 0.7, lit)), vLit);
      float seen = 1.0 - smoothstep(uFog.x, uFog.y, vFar);
      seen *= smoothstep(0.0, 0.08, uDraw * 1.1 - ((vAt.x + 90.0) / 180.0 * 0.6 + (vAt.z + 60.0) / 120.0 * 0.4));
      oColor = vec4(mix(${INK}, color, seen), seen);
      oShape = vec4(n.xz * 0.5 + 0.5, vLit, vId);
    }`,
});

/** Plain ink behind everything. */
export const ground = () => new ShaderMaterial({
  glslVersion: GLSL3, depthTest: false, depthWrite: false,
  vertexShader: 'void main() { gl_Position = vec4(position.xy, 1.0, 1.0); }',
  fragmentShader: `layout(location = 0) out vec4 oColor; layout(location = 1) out vec4 oShape; void main() { oColor = vec4(${INK}, 0.0); oShape = vec4(0.0); }`,
});

export const outline = (color: Texture, shape: Texture) => new ShaderMaterial({
  glslVersion: GLSL3,
  depthTest: false,
  uniforms: {
    tColor: { value: color }, tShape: { value: shape }, uPixel: { value: new Vector2() },
    /** Quiet area for the words: how strong, and whether it lies on the left (0) or at the bottom (1). */
    uVeil: { value: 0 }, uSide: { value: 0 }, uEdge: { value: 0.4 }, uBand: { value: 0.18 }, uFlood: { value: 0 },
  },
  vertexShader: 'out vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
  fragmentShader: `
    precision highp float;
    in vec2 vUv; out vec4 oColor;
    uniform sampler2D tColor, tShape; uniform vec2 uPixel; uniform float uVeil, uSide, uEdge, uBand, uFlood;
    float gap(vec4 a, vec4 b) { return max(step(0.002, abs(a.w - b.w)), smoothstep(0.12, 0.4, distance(a.xy, b.xy))); }
    void main() {
      vec4 mid = texture(tShape, vUv), base = texture(tColor, vUv);
      vec2 x = vec2(uPixel.x, 0.0), y = vec2(0.0, uPixel.y);
      float edge = 0.0, seen = base.a;
      vec4 s;
      s = texture(tShape, vUv + x); edge += gap(mid, s); s = texture(tShape, vUv - x); edge += gap(mid, s);
      s = texture(tShape, vUv + y); edge += gap(mid, s); s = texture(tShape, vUv - y); edge += gap(mid, s);
      seen = max(seen, max(max(texture(tColor, vUv + x).a, texture(tColor, vUv - x).a), max(texture(tColor, vUv + y).a, texture(tColor, vUv - y).a)));
      vec3 color = mix(base.rgb, mix(vec3(0.83, 0.868, 0.965), ${INK}, step(0.5, mid.z) * step(0.001, mid.w)), clamp(edge * 0.5, 0.0, 1.0) * seen);
      float calm = uSide < 0.5 ? 1.0 - smoothstep(uEdge - 0.1, uEdge + 0.12, vUv.x) : smoothstep(uEdge - uBand, uEdge, 1.0 - vUv.y);
      color = mix(color, ${INK}, calm * uVeil);
      color = mix(color, ${CREAM}, uFlood);
      oColor = vec4(color, 1.0);
    }`,
});

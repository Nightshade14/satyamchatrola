import Lenis from 'lenis';

/** A new wheel gesture starts after this many milliseconds without a wheel event. */
const GESTURE_GAP = 200;

type WheelDevice = 'mouse' | 'touchpad';

/**
 * Browsers do not say which device sent a wheel event. A mouse wheel turns in notches, which browsers
 * report as multiples of 120, or as fractions of a pixel on macOS. A touchpad reports small whole pixels.
 * A wrong guess changes only the smoothness, never the distance.
 */
export function wheelDevice(deltaY: number, wheelDeltaY: number): WheelDevice {
  const notch = wheelDeltaY !== 0 && wheelDeltaY % 120 === 0;
  const macNotch = deltaY !== 0 && Number.isInteger(deltaY / 4.000244140625);
  return notch || macNotch ? 'mouse' : 'touchpad';
}

/**
 * Smooths the steps of a mouse wheel. A page moves exactly as far as it would without this.
 * Touchpads and touch screens are already smooth, so their events go to the browser unchanged.
 */
export function smoothScroll(): void {
  let device: WheelDevice = 'touchpad';
  let last = -Infinity;
  const lenis = new Lenis({
    autoRaf: true,
    anchors: true,
    lerp: 0.12,
    virtualScroll: ({ event }) => {
      if (!(event instanceof WheelEvent)) return true;
      if (event.timeStamp - last > GESTURE_GAP) {
        device = wheelDevice(event.deltaY, (event as WheelEvent & { wheelDeltaY: number }).wheelDeltaY);
      }
      last = event.timeStamp;
      const smooth = device === 'mouse' && !document.body.classList.contains('menu-open');
      if (!smooth) lenis.reset();
      return smooth;
    },
  });
  // A glide controls the page for about a second after it looks still, and would undo the End key,
  // a Tab to a link further down, or a drag of the scroll bar. Any of these ends the glide.
  for (const type of ['keydown', 'pointerdown']) window.addEventListener(type, () => lenis.reset(), { capture: true });
}

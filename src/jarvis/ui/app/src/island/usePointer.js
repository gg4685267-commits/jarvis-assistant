import { useCallback, useEffect, useRef, useState } from 'react';

/**
 * How the pill shares the mouse with the apps underneath it.
 *
 * The island sits over the top of the screen, where browser tabs and title
 * bars live. It used to take the mouse the instant the cursor touched it, so
 * a click aimed at a tab underneath hit the island instead (2026-10-08).
 *
 * - peek:  the cursor is passing over. The pill fades so what is behind shows
 *          through, and clicks still go to the app underneath.
 * - awake: the cursor rested on it for DWELL_MS. Now it takes clicks and drags.
 * - drag:  it follows the pointer, tilting in 3D with the drag's velocity, and
 *          remembers where it was dropped. Double-click puts it back.
 */
export const DWELL_MS = 350;
const DRAG_THRESHOLD_PX = 4;
const MAX_TILT_DEG = 18;
const TILT_PER_PX = 1.4;

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

export function tiltFor(vx, vy) {
  return {
    x: clamp(-vy * TILT_PER_PX, -MAX_TILT_DEG, MAX_TILT_DEG),
    y: clamp(vx * TILT_PER_PX, -MAX_TILT_DEG, MAX_TILT_DEG),
  };
}

export function useIslandPointer(onTap) {
  const bridge = typeof window !== 'undefined' ? window.jarvisIsland : undefined;
  const [peek, setPeek] = useState(false);
  const [awake, setAwake] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [tilt, setTilt] = useState({ x: 0, y: 0 });
  const [ripple, setRipple] = useState(null);
  const dwell = useRef(null);
  const drag = useRef(null);
  const frame = useRef(0);
  const swallowClick = useRef(false);

  const wake = useCallback(
    (value) => {
      setAwake(value);
      bridge?.setInteractive(value);
    },
    [bridge],
  );

  useEffect(() => () => {
    clearTimeout(dwell.current);
    cancelAnimationFrame(frame.current);
  }, []);

  const onMouseEnter = () => {
    setPeek(true);
    clearTimeout(dwell.current);
    dwell.current = setTimeout(() => {
      setPeek(false);
      wake(true);
    }, DWELL_MS);
  };

  const onMouseLeave = () => {
    clearTimeout(dwell.current);
    setPeek(false);
    if (!drag.current) wake(false);
  };

  const onPointerDown = (e) => {
    if (!awake || e.button !== 0) return;
    e.currentTarget.setPointerCapture?.(e.pointerId);
    const rect = e.currentTarget.getBoundingClientRect();
    setRipple({ x: e.clientX - rect.left, y: e.clientY - rect.top, key: e.timeStamp });
    drag.current = {
      sx: e.screenX, sy: e.screenY,
      wx: window.screenX, wy: window.screenY,
      lx: e.screenX, ly: e.screenY,
      moved: false, target: null,
    };
  };

  const onPointerMove = (e) => {
    const d = drag.current;
    if (!d) return;
    const dx = e.screenX - d.sx;
    const dy = e.screenY - d.sy;
    if (!d.moved && Math.hypot(dx, dy) < DRAG_THRESHOLD_PX) return;
    if (!d.moved) {
      d.moved = true;
      setDragging(true);
    }
    setTilt(tiltFor(e.screenX - d.lx, e.screenY - d.ly));
    d.lx = e.screenX;
    d.ly = e.screenY;
    d.target = { x: d.wx + dx, y: d.wy + dy };
    // One move per frame: pointer events arrive faster than the window can follow.
    if (!frame.current) {
      frame.current = requestAnimationFrame(() => {
        frame.current = 0;
        if (drag.current?.target) bridge?.moveTo(drag.current.target.x, drag.current.target.y);
      });
    }
  };

  const onPointerUp = (e) => {
    const d = drag.current;
    drag.current = null;
    e.currentTarget.releasePointerCapture?.(e.pointerId);
    if (!d?.moved) return;
    if (d.target) bridge?.moveTo(d.target.x, d.target.y);
    bridge?.savePosition();
    swallowClick.current = true; // the click that ends a drag is not a tap
    setDragging(false);
    setTilt({ x: 0, y: 0 }); // springs back level (CSS transition)
  };

  const onClick = () => {
    if (swallowClick.current) {
      swallowClick.current = false;
      return;
    }
    onTap?.();
  };

  const onDoubleClick = () => bridge?.resetPosition();

  return {
    state: { peek, awake, dragging, tilt, ripple },
    handlers: {
      onMouseEnter, onMouseLeave, onPointerDown, onPointerMove,
      onPointerUp, onPointerCancel: onPointerUp, onClick, onDoubleClick,
    },
  };
}

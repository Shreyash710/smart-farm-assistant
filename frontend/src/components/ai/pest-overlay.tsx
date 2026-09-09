import { useEffect, useRef, useState, type ReactNode } from 'react';
import type { PestDetection } from '@/lib/types';

interface PestOverlayProps {
  src: string;
  pests: PestDetection[];
  naturalWidth?: number;
  naturalHeight?: number;
  alt?: string;
  className?: string;
  renderLabel?: (pest: PestDetection, index: number) => ReactNode;
}

/**
 * Displays the scan image with detector bounding boxes.
 *
 * The FastAPI/YOLO response uses [x1, y1, x2, y2] pixel coordinates.
 * We convert those coordinates to CSS width/height after the image is
 * rendered so the boxes stay aligned when the browser resizes the image.
 */
export function PestOverlay({
  src,
  pests,
  naturalWidth,
  naturalHeight,
  alt = 'Plant scan',
  className,
  renderLabel,
}: PestOverlayProps) {
  const imgRef = useRef<HTMLImageElement>(null);
  const [displaySize, setDisplaySize] = useState<{
    w: number;
    h: number;
  } | null>(null);
  const [natural, setNatural] = useState<{
    w: number;
    h: number;
  } | null>(
    naturalWidth && naturalHeight
      ? { w: naturalWidth, h: naturalHeight }
      : null,
  );

  useEffect(() => {
    const updateSize = () => {
      const el = imgRef.current;
      if (!el) return;

      const rect = el.getBoundingClientRect();

      setDisplaySize({
        w: rect.width,
        h: rect.height,
      });

      if (el.naturalWidth && el.naturalHeight) {
        setNatural({
          w: el.naturalWidth,
          h: el.naturalHeight,
        });
      }
    };

    updateSize();
    window.addEventListener('resize', updateSize);

    return () => {
      window.removeEventListener('resize', updateSize);
    };
  }, [src]);

  const scaleX =
    natural && displaySize
      ? displaySize.w / natural.w
      : 1;

  const scaleY =
    natural && displaySize
      ? displaySize.h / natural.h
      : 1;

  return (
    <div
      className={`relative inline-block w-full ${className ?? ''}`}
    >
      <img
        ref={imgRef}
        src={src}
        alt={alt}
        className="block max-h-[440px] w-full rounded-2xl object-contain"
        onLoad={(event) => {
          const image = event.currentTarget;

          setNatural({
            w: image.naturalWidth,
            h: image.naturalHeight,
          });

          const rect = image.getBoundingClientRect();

          setDisplaySize({
            w: rect.width,
            h: rect.height,
          });
        }}
      />

      {displaySize &&
        natural &&
        pests.map((pest, index) => {
          // Backend bbox is [x1, y1, x2, y2].
          const [x1, y1, x2, y2] = pest.bbox;

          const safeX1 = Math.max(0, Math.min(x1, natural.w));
          const safeY1 = Math.max(0, Math.min(y1, natural.h));
          const safeX2 = Math.max(safeX1, Math.min(x2, natural.w));
          const safeY2 = Math.max(safeY1, Math.min(y2, natural.h));

          const left = safeX1 * scaleX;
          const top = safeY1 * scaleY;
          const width = Math.max(
            8,
            (safeX2 - safeX1) * scaleX,
          );
          const height = Math.max(
            8,
            (safeY2 - safeY1) * scaleY,
          );

          return (
            <div
              key={`${pest.class}-${index}`}
              className="pointer-events-none absolute rounded-md border-2 border-destructive bg-destructive/10 shadow-[0_0_0_1px_rgba(255,255,255,0.35)]"
              style={{
                left: `${left}px`,
                top: `${top}px`,
                width: `${width}px`,
                height: `${height}px`,
              }}
            >
              <span className="absolute left-0 top-0 -translate-y-full whitespace-nowrap rounded-md bg-destructive px-1.5 py-1 text-[10px] font-semibold leading-none text-destructive-foreground shadow-sm">
                {renderLabel
                  ? renderLabel(pest, index)
                  : `#${index + 1} ${pest.class} • ${(
                      pest.confidence * 100
                    ).toFixed(0)}%`}
              </span>
            </div>
          );
        })}
    </div>
  );
}

import React from "react";
import { AbsoluteFill, Composition, interpolate, useCurrentFrame, useVideoConfig } from "remotion";
import { ThreeFxScene } from "./ThreeFxScene";

// type, not interface: Remotion needs an index signature on props
export type ThreeFxProps = {
  seed: number;
  title: string;
  subjectColor: string;
  keyColor: string;
  accentColor: string;
  background: string;
  particles: number;
};

const Title: React.FC<{ text: string }> = ({ text }) => {
  const frame = useCurrentFrame();
  const { width, height, durationInFrames } = useVideoConfig();
  const opacity = interpolate(frame, [6, 14, durationInFrames - 14, durationInFrames - 6], [0, 1, 1, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const size = Math.min(width, height) * 0.06;
  return (
    <AbsoluteFill style={{ padding: `${height * 0.12}px ${width * 0.12}px ${height * 0.2}px ${width * 0.08}px`, justifyContent: "flex-end", alignItems: "center" }}>
      <div
        style={{
          opacity,
          color: "#fff",
          background: "rgba(0,0,0,0.62)",
          boxShadow: `0 0 ${size * 0.35}px rgba(0,0,0,0.62)`,
          borderRadius: size * 0.3,
          padding: `${size * 0.2}px ${size * 0.4}px`,
          fontFamily: '"Noto Sans TC","Noto Sans CJK TC","Microsoft JhengHei",sans-serif',
          fontWeight: 600,
          fontSize: size,
          textAlign: "center",
        }}
      >
        {text}
      </div>
    </AbsoluteFill>
  );
};

const ThreeFx: React.FC<ThreeFxProps> = (props) => (
  <AbsoluteFill style={{ background: props.background }}>
    <ThreeFxScene {...props} />
    <Title text={props.title} />
  </AbsoluteFill>
);

const defaults: ThreeFxProps = {
  seed: 20260101,
  title: "FrameCraft",
  subjectColor: "#C9D2D6",
  keyColor: "#FFE9C8",
  accentColor: "#8FD3FF",
  background: "#1B2024",
  particles: 260,
};

export const Root: React.FC = () => (
  <>
    <Composition id="ThreeFx" component={ThreeFx} durationInFrames={96} fps={24} width={1080} height={1920} defaultProps={defaults} />
    <Composition id="ThreeFxWide" component={ThreeFx} durationInFrames={96} fps={24} width={1920} height={1080} defaultProps={defaults} />
  </>
);

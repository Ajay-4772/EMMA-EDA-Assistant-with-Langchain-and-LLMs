interface Props {
  size?: number;
  className?: string;
}

export default function EmmaLogo({ size = 32, className = "" }: Props) {
  return (
    <img
      src="/emma-logo.svg"
      alt="EMMA"
      width={size}
      height={size}
      className={`shrink-0 select-none ${className}`}
      draggable={false}
    />
  );
}

'use client';

import { Button } from '@/components/livekit/button';
import { useState, useEffect, useRef } from 'react';

function WelcomeImage() {
  return (
    <svg
      width="64"
      height="64"
      viewBox="0 0 64 64"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className="text-fg0 mb-4 size-16"
    >
      <path
        d="M32 8C32 6.93913 31.5786 5.92172 30.8284 5.17157C30.0783 4.42143 29.0609 4 28 4C26.9391 4 25.9217 4.42143 25.1716 5.17157C24.4214 5.92172 24 6.93913 24 8V16H16C14.9391 16 13.9217 16.4214 13.1716 17.1716C12.4214 17.9217 12 18.9391 12 20C12 21.0609 12.4214 22.0783 13.1716 22.8284C13.9217 23.5786 14.9391 24 16 24H24V32H16C14.9391 32 13.9217 32.4214 13.1716 33.1716C12.4214 33.9217 12 34.9391 12 36C12 37.0609 12.4214 38.0783 13.1716 38.8284C13.9217 39.5786 14.9391 40 16 40H24V48H16C14.9391 48 13.9217 48.4214 13.1716 49.1716C12.4214 49.9217 12 50.9391 12 52C12 53.0609 12.4214 54.0783 13.1716 54.8284C13.9217 55.5786 14.9391 56 16 56H28C29.0609 56 30.0783 55.5786 30.8284 54.8284C31.5786 54.0783 32 53.0609 32 52V8ZM48 16H40V24H48C49.0609 24 50.0783 23.5786 50.8284 22.8284C51.5786 22.0783 52 21.0609 52 20C52 18.9391 51.5786 17.9217 50.8284 17.1716C50.0783 16.4214 49.0609 16 48 16ZM48 32H40V40H48C49.0609 40 50.0783 39.5786 50.8284 38.8284C51.5786 38.0783 52 37.0609 52 36C52 34.9391 51.5786 33.9217 50.8284 33.1716C50.0783 32.4214 49.0609 32 48 32Z"
        fill="currentColor"
      />
    </svg>
  );
}

interface WelcomeViewProps {
  startButtonText: string;
  onStartCall: () => void;
}

export const WelcomeView = ({
  startButtonText,
  onStartCall,
  ref,
}: React.ComponentProps<'div'> & WelcomeViewProps) => {
  const [playerName, setPlayerName] = useState('');
  const [mounted, setMounted] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  // Handle autofocus on client-side only
  useEffect(() => {
    setMounted(true);
    if (inputRef.current) {
      inputRef.current.focus();
    }
  }, []);

  const handleStart = () => {
    if (playerName.trim()) {
      // Store player name for the agent to use
      if (typeof window !== 'undefined') {
        sessionStorage.setItem('improv_player_name', playerName.trim());
      }
      onStartCall();
    }
  };

  return (
    <div ref={ref}>
      <section className="bg-background flex flex-col items-center justify-center text-center">
        <WelcomeImage />

        <h1 className="text-foreground text-3xl font-bold mt-4 mb-2">
          🎭 Improv Battle
        </h1>

        <p className="text-foreground max-w-prose pt-1 leading-6 font-medium mb-6">
          Ready for an improv challenge? The AI host will give you scenarios to act out!
        </p>

        <div className="w-64 mb-4">
          <label htmlFor="player-name" className="text-foreground text-sm font-medium block mb-2 text-left">
            Your Name
          </label>
          <input
            ref={inputRef}
            id="player-name"
            type="text"
            value={playerName}
            onChange={(e) => setPlayerName(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && playerName.trim() && handleStart()}
            placeholder="Enter your name"
            className="w-full px-4 py-2 bg-background border border-border rounded-md text-foreground focus:outline-none focus:ring-2 focus:ring-primary"
            suppressHydrationWarning
          />
        </div>

        <Button 
          variant="primary" 
          size="lg" 
          onClick={handleStart} 
          className="w-64 font-mono"
          disabled={!playerName.trim()}
          suppressHydrationWarning
        >
          Start Improv Battle
        </Button>
      </section>

      <div className="fixed bottom-5 left-0 flex w-full items-center justify-center">
        <p className="text-muted-foreground max-w-prose pt-1 text-xs leading-5 font-normal text-pretty md:text-sm">
          Powered by LiveKit Agents •{' '}
          <a
            target="_blank"
            rel="noopener noreferrer"
            href="https://murf.ai"
            className="underline"
          >
            Murf Falcon TTS
          </a>
        </p>
      </div>
    </div>
  );
};

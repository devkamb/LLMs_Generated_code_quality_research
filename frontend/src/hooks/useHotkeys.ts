
import { useEffect } from 'react';

type HotkeyCallback = (event: KeyboardEvent) => void;
type Hotkeys = [string, HotkeyCallback][];

export const useHotkeys = (hotkeys: Hotkeys) => {
  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      hotkeys.forEach(([key, callback]) => {
        const keys = key.split('+');
        const isCtrl = keys.includes('Ctrl') && (event.ctrlKey || event.metaKey);
        const isShift = keys.includes('Shift') && event.shiftKey;
        const isAlt = keys.includes('Alt') && event.altKey;
        const mainKey = keys[keys.length - 1].toLowerCase();

        if (event.key.toLowerCase() === mainKey &&
            (keys.includes('Ctrl') ? isCtrl : true) &&
            (keys.includes('Shift') ? isShift : true) &&
            (keys.includes('Alt') ? isAlt : true)) {
          event.preventDefault();
          callback(event);
        }
      });
    };

    window.addEventListener('keydown', handleKeyDown);

    return () => {
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [hotkeys]);
};

export default useHotkeys;

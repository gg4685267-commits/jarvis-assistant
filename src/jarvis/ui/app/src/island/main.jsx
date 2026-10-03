import React from 'react';
import { createRoot } from 'react-dom/client';
import { Island } from './Island';
import './island.css';

createRoot(document.getElementById('island-root')).render(
  <React.StrictMode>
    <Island />
  </React.StrictMode>,
);

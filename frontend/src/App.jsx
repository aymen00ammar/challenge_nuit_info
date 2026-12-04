import React from 'react';
import { Routes, Route, Navigate } from 'react-router-dom';
import Navbar from './Navbar';
import CopilotPage from './CopilotPage';
import TransparencyPage from './TransparencyPage';

function App() {
  return (
    <>
      <Navbar />
      <Routes>
        <Route path="/" element={<CopilotPage />} />
        <Route path="/copilot" element={<Navigate to="/" replace />} />
        <Route path="/transparency" element={<TransparencyPage />} />
        <Route path="/about" element={<Navigate to="/transparency" replace />} />
        <Route path="/login" element={<Navigate to="/" replace />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </>
  );
}

export default App;

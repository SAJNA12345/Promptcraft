import React from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import ProtectedRoute from "./components/ProtectedRoute";
import LoginPage from "./pages/LoginPage";
import PromptStudioPage from "./pages/PromptStudioPage";

export default function App() {
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route
        path="/studio"
        element={
          <ProtectedRoute>
            <PromptStudioPage />
          </ProtectedRoute>
        }
      />
      <Route path="*" element={<Navigate to="/studio" replace />} />
    </Routes>
  );
}
